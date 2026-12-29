// Package discover ports src/discover.ts: model discovery against a LiteLLM proxy.
//
// Ports src/discover.ts
package discover

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/url"
	"slices"
	"strings"
	"sync"

	"github.com/Pi-in-Go/PiG/ai"
	"github.com/balcsida/pi-provider-litellm/pig/extensions/litellm/internal/catalog"
	"github.com/balcsida/pi-provider-litellm/pig/extensions/litellm/internal/modelgroups"
	"github.com/balcsida/pi-provider-litellm/pig/extensions/litellm/internal/protocols"
	"github.com/balcsida/pi-provider-litellm/pig/extensions/litellm/internal/proxyversion"
	"github.com/balcsida/pi-provider-litellm/pig/extensions/litellm/internal/thinking"
	"github.com/balcsida/pi-provider-litellm/pig/extensions/litellm/internal/types"
)

const healthDetailConcurrency = 8

// orderedGroups is a Map keyed by route that remembers insertion order.
type orderedGroups[V any] struct {
	routes []string
	rows   map[string][]V
}

func (g *orderedGroups[V]) add(route string, row V) {
	if g.rows == nil {
		g.rows = map[string][]V{}
	}
	if _, ok := g.rows[route]; !ok {
		g.routes = append(g.routes, route)
	}
	g.rows[route] = append(g.rows[route], row)
}

// looseRows decodes /v1/models and /health leniently: the TypeScript validates each field with
// wireString, so a mistyped row or field is skipped instead of failing the response.
type looseRows struct {
	Data             []any `json:"data"`
	HealthyEndpoints []any `json:"healthy_endpoints"`
}

func looseString(row any, key string) string {
	fields, _ := row.(map[string]any)
	value, _ := fields[key].(string)
	return value
}

func modelsListEntries(rows []any) []types.ModelsListEntry {
	entries := make([]types.ModelsListEntry, len(rows))
	for i, row := range rows {
		entries[i] = types.ModelsListEntry{ID: looseString(row, "id"), OwnedBy: looseString(row, "owned_by")}
	}
	return entries
}

// listedModelIDs: the ids `/v1/models` lists are the names this credential can call.
func listedModelIDs(result FetchResult[looseRows]) map[string]bool {
	ids := map[string]bool{}
	for _, row := range result.Data.Data {
		ids[looseString(row, "id")] = true
	}
	return ids
}

func isMissingOrDenied(status int) bool {
	return status == 401 || status == 403 || status == 404
}

// isPaused is isPaused: a deployment paused in LiteLLM's Model Management (v1.87.0+) keeps its
// /model/info row with `model_info.blocked: true`, but the router never serves it and /v1/models
// hides a route whose every deployment is paused. It is no evidence for its route and publishes
// nothing.
func isPaused(entry *types.ModelInfoEntry) bool {
	return entry != nil && entry.ModelInfo != nil && entry.ModelInfo.Blocked != nil && *entry.ModelInfo.Blocked
}

// perMillionTokens converts a LiteLLM per-token rate to Pi's per-million display rate.
func perMillionTokens(value *float64) (float64, bool) {
	if value == nil || math.IsNaN(*value) || math.IsInf(*value, 0) || *value < 0 {
		return 0, false
	}
	return *value * 1_000_000, true
}

func routingGroupCost(info *types.ModelGroupInfoEntry, field string) float64 {
	// The top-level input and output rates are the group's widest; LiteLLM reports no top-level cache rate.
	var direct *float64
	switch field {
	case "input_cost_per_token":
		direct = info.InputCostPerToken
	case "output_cost_per_token":
		direct = info.OutputCostPerToken
	}
	if rate, ok := perMillionTokens(direct); ok {
		return rate
	}
	if len(info.DeploymentPricing) == 0 {
		return 0
	}
	// LiteLLM bills a cache rate an entry omits at that entry's input rate (v1.103.0 and later; zero
	// before, so never an understatement), as inputRateCachePrice prices a `/model/info` deployment.
	// A group carries no catalog or family evidence that would keep the rate unknown.
	cache := strings.HasPrefix(field, "cache_")
	var widest float64
	for index, pricing := range info.DeploymentPricing {
		rate, ok := perMillionTokens(pricing.Costs[field])
		if !ok && cache {
			rate, ok = perMillionTokens(pricing.Costs["input_cost_per_token"])
		}
		if !ok {
			return 0
		}
		if index == 0 || rate > widest {
			widest = rate
		}
	}
	return widest
}

// `/model_group/info` merges limits with max and capabilities with OR, so these values describe
// the group as a whole, not whichever member answers a request. They are applied as LiteLLM
// reports them, and discovery warns about the difference.
func routingGroupLimit(value *float64, fallback int) int {
	if value == nil || math.IsNaN(*value) || math.IsInf(*value, 0) || *value <= 0 ||
		*value > 1<<53 || math.Trunc(*value) != *value {
		return fallback
	}
	return int(*value)
}

// routingGroupReasoningLevels: a declared list answers every level, like a deployment's
// reasoning_effort_levels. Without one (LiteLLM reports none when any member is unknown), off and
// the standard levels keep Pi's defaults, as for a deployment with no level evidence, and
// xhigh/max need explicit support.
func routingGroupReasoningLevels(info *types.ModelGroupInfoEntry) ai.ThinkingLevelMap {
	if info.SupportedReasoningEfforts == nil {
		return ai.ThinkingLevelMap{ai.ThinkingXHigh: nil, ai.ThinkingMax: nil}
	}
	declared := map[string]bool{}
	for _, effort := range info.SupportedReasoningEfforts {
		declared[strings.TrimSpace(effort)] = true
	}
	levels := ai.ThinkingLevelMap{}
	for _, definition := range thinking.Definitions {
		if declared[definition.Effort] {
			effort := definition.Effort
			levels[definition.Level] = &effort
		} else {
			levels[definition.Level] = nil
		}
	}
	return levels
}

// routingGroupCarrier: LiteLLM does not merge supported_openai_params; the row keeps the last
// member's list, so this carrier evidence speaks for one deployment.
func routingGroupCarrier(info *types.ModelGroupInfoEntry) bool {
	return slices.Contains(info.SupportedOpenAIParams, "reasoning_effort") || len(info.SupportedReasoningEfforts) > 0
}

// routingGroupAPI: `/model_group/info` lists callable names that `/model/info` omits: routing
// groups, key and team aliases, and team public model names. Each row merges the deployments
// behind the name, so its endpoint list is the union of what any member supports; Chat
// Completions, which LiteLLM serves for every chat deployment, stays the transport unless no
// member offers it.
func routingGroupAPI(info *types.ModelGroupInfoEntry) (ai.API, bool) {
	mode := modelgroups.NormalizedMode(info.Mode)
	if mode == modelgroups.ModeUnsupported {
		return "", false
	}
	if info.SupportedEndpoints == nil {
		if mode == modelgroups.ModeResponses {
			return ai.APIOpenAIResponses, true
		}
		return ai.APIOpenAICompletions, true
	}
	if slices.Contains(info.SupportedEndpoints, "/v1/chat/completions") {
		return ai.APIOpenAICompletions, true
	}
	if slices.Contains(info.SupportedEndpoints, "/v1/responses") {
		return ai.APIOpenAIResponses, true
	}
	return "", false
}

// toolReasoningBridgeFloor: LiteLLM's Chat handler sends an openai or azure GPT-5.4+ request that
// carries function tools and a reasoning effort through the Responses API, which accepts the pair:
// GPT-5.4 to 5.x since v1.82.2, GPT-6 since v1.100.3. It recognizes the model by its deployment name.
var toolReasoningBridgeFloor = proxyversion.Floor{1, 100, 3}

func mapFromRoutingGroupInfo(info *types.ModelGroupInfoEntry, proxyVersion *proxyversion.Version) *types.DiscoveredModel {
	if info == nil {
		return nil
	}
	id, ok := modelgroups.WireString(info.ModelGroup)
	if !ok {
		return nil
	}
	id = strings.TrimSpace(id)
	// A wildcard route is not addressable, and `/model_group/info` may list expanded ids.
	if id == "" || strings.Contains(id, "*") {
		return nil
	}
	// LiteLLM lists the A2A agents a key may call as `a2a/<name>` groups; `/model/info` lists none,
	// and an agent is not a model Pi can drive.
	if slices.Contains(info.Providers, "a2a") {
		return nil
	}
	api, ok := routingGroupAPI(info)
	if !ok {
		return nil
	}
	input := []string{"text"}
	if info.SupportsVision {
		input = []string{"text", "image"}
	}
	reasoning := info.SupportsReasoning
	carrier := reasoning && routingGroupCarrier(info)
	model := &types.DiscoveredModel{
		ID: id,
		// Group metadata is merged, not deployment evidence, so it stays ineligible for route-name
		// catalog enrichment.
		Name:                    id + " (incomplete metadata)",
		API:                     api,
		Input:                   input,
		Cost:                    ai.ModelCost{Input: routingGroupCost(info, "input_cost_per_token"), Output: routingGroupCost(info, "output_cost_per_token"), CacheRead: routingGroupCost(info, "cache_read_input_token_cost"), CacheWrite: routingGroupCost(info, "cache_creation_input_token_cost")},
		ContextWindow:           routingGroupLimit(info.MaxInputTokens, modelgroups.DefaultContextWindow()),
		MaxTokens:               routingGroupLimit(info.MaxOutputTokens, modelgroups.DefaultMaxTokens),
		LiteLLMDiscoveryVersion: types.DiscoveryVersion,
	}
	var vendorCompat *ai.ModelCompat
	if api == ai.APIOpenAICompletions {
		vendorCompat = &ai.ModelCompat{SupportsStore: boolPtr(false)}
	}
	var semanticCompat *modelgroups.ReasoningCompat
	if carrier {
		semanticCompat = &modelgroups.ReasoningCompat{SupportsReasoningEffort: boolPtr(true)}
	}
	var semanticLevels ai.ThinkingLevelMap
	if reasoning {
		semanticLevels = routingGroupReasoningLevels(info)
	}
	policy := modelgroups.CloseSerializerPolicy(modelgroups.CloseSerializerPolicyInput{
		API:                              types.LiteLLMApi(api),
		Reasoning:                        reasoning,
		VendorCompat:                     vendorCompat,
		SemanticCompat:                   semanticCompat,
		SemanticLevels:                   semanticLevels,
		RequireChatCarrier:               true,
		AllowInferredChatCarrier:         boolPtr(false),
		AcceptsResponsesReasoningControl: carrier,
	})
	model.Reasoning, model.ThinkingLevelMap, model.Compat = policy.Reasoning, policy.ThinkingLevelMap, policy.Compat
	// Cache restore rebuilds the level map from this flag; without it every Responses
	// thinking level would come back denied.
	model.LiteLLMResponsesReasoningControl = api == ai.APIOpenAIResponses && carrier
	// No member is identified, so a GPT-5.5+ member cannot be ruled out. Below the bridge floor, or
	// with no readable version, dropping reasoning from a Chat tool request only degrades it, while
	// keeping it fails the request on GPT-5.5+.
	if api == ai.APIOpenAICompletions && carrier && !proxyversion.AtLeast(proxyVersion, toolReasoningBridgeFloor) {
		model.LiteLLMPolicy = &types.LiteLLMModelPolicy{DropToolReasoning: true}
	}
	return model
}

type routingGroupKnown struct {
	routes         map[string]bool
	pausedRoutes   map[string]bool
	wildcardRoutes []string
	existingIDs    map[string]bool
}

// fetchModelInfoRows is fetchModelInfoRows. LiteLLM serves this list at both paths. `/model/info` goes first, because a
// key or gateway limited to named routes may have only that one; `/v1/model/info` is for a reverse proxy that forwards
// only `/v1/`, which answers the other with whatever it has: a 404, a 503 or its own web page. No rows means LiteLLM
// lists none or neither path can be read. A server error may be a passing one, so it fails the discovery, unless the
// other path has the list or refuses the key.
func fetchModelInfoRows(ctx context.Context, base, apiKey string, options Options) ([]types.ModelInfoEntry, error) {
	var failure error
	for _, path := range []string{"/model/info", "/v1/model/info"} {
		result, err := FetchJSON[types.ModelInfoResponse](ctx, base+path, apiKey, options)
		switch {
		case errors.Is(err, errNotJSON):
			// Not LiteLLM's answer. Any other error, such as a timeout, would repeat on the other path.
		case err != nil:
			return nil, err
		case result.OK:
			if result.Data.Data != nil {
				return result.Data.Data, nil
			}
		case result.Status == 401 || result.Status == 403:
			failure = nil
		case result.Status != 404 && failure == nil:
			failure = fmt.Errorf("%s returned %d", path, result.Status)
		}
	}
	return nil, failure
}

type modelGroupRowsResult struct {
	rows []types.ModelGroupInfoEntry
	err  error
}

// fetchModelGroupRows: the endpoint is best effort, so a denial, a failed request or a malformed
// 200 body yields no rows. Only a cancelled discovery fails.
func fetchModelGroupRows(ctx context.Context, base, apiKey string, options Options) ([]types.ModelGroupInfoEntry, error) {
	result, err := FetchJSON[types.ModelGroupInfoResponse](ctx, base+"/model_group/info", apiKey, options)
	if err != nil {
		// A caller-cancelled discovery must not return a partial catalog as if it succeeded.
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, nil
	}
	if !result.OK {
		return nil, nil
	}
	return result.Data.Data, nil
}

// discoverRoutingGroups: LiteLLM routing groups are callable model names listed by `/v1/models`
// and `/model_group/info` but never by `/model/info`. A virtual key usually cannot read
// `/router/settings`, so member deployments are unavailable; the merged row is the authority.
func discoverRoutingGroups(rows []types.ModelGroupInfoEntry, known routingGroupKnown, proxyVersion *proxyversion.Version) []types.DiscoveredModel {
	var models []types.DiscoveredModel
	for index := range rows {
		row := &rows[index]
		id, ok := modelgroups.WireString(row.ModelGroup)
		if !ok {
			continue
		}
		id = strings.TrimSpace(id)
		if id == "" || known.routes[id] || known.pausedRoutes[id] || known.existingIDs[id] ||
			slices.ContainsFunc(known.wildcardRoutes, func(route string) bool { return WildcardMatches(route, id) }) {
			continue
		}
		if model := mapFromRoutingGroupInfo(row, proxyVersion); model != nil {
			models = append(models, *model)
		}
	}
	return models
}

// DiscoverModels is discoverModels.
func DiscoverModels(ctx context.Context, baseURL, apiKey string, options Options) (*types.DiscoveryResult, error) {
	base, err := protocols.NormalizeBaseURL(baseURL, options.AllowInsecureHTTP)
	if err != nil {
		return nil, err
	}
	options.progress("Querying /model/info endpoint...")
	rows, err := fetchModelInfoRows(ctx, base, apiKey, options)
	if err != nil {
		return nil, err
	}
	// An empty /model/info list is treated like an unavailable endpoint: some proxies answer 200
	// with no rows for keys that can still list models through /v1/models.
	// A route whose every deployment is paused publishes nothing, including when
	// `/model_group/info` still lists its name.
	pausedRoutes := map[string]bool{}
	for index := range rows {
		entry := &rows[index]
		if route := strings.TrimSpace(entry.ModelName); route != "" && isPaused(entry) {
			pausedRoutes[route] = true
		}
	}
	rows = slices.DeleteFunc(rows, func(entry types.ModelInfoEntry) bool { return isPaused(&entry) })
	if len(rows) > 0 {
		return discoverFromModelInfo(ctx, base, apiKey, options, rows, pausedRoutes)
	}
	options.progress("/model/info unavailable or empty, trying /v1/models...")
	listResult, err := FetchJSON[looseRows](ctx, base+"/v1/models", apiKey, options)
	if err != nil {
		return nil, err
	}
	if !listResult.OK {
		if isMissingOrDenied(listResult.Status) {
			options.progress("/v1/models unavailable, falling back to /health endpoint...")
			models, err := discoverFromHealth(ctx, base, apiKey, options)
			if err != nil {
				return nil, err
			}
			if len(models) > 0 {
				return &types.DiscoveryResult{Source: types.SourceHealth, Models: deduplicateModels(models)}, nil
			}
		}
		return nil, fmt.Errorf("/v1/models returned %d", listResult.Status)
	}
	models := []types.DiscoveredModel{}
	for _, entry := range modelsListEntries(listResult.Data.Data) {
		if model := mapFromModelsList(entry); model != nil {
			models = append(models, *model)
		}
	}
	return &types.DiscoveryResult{Source: types.SourceModelsList, Models: deduplicateModels(models)}, nil
}

type reducedGroup struct {
	route              string
	model              *types.DiscoveredModel
	deploymentFamilies []modelgroups.FamilyEvidence
}

func discoverFromModelInfo(
	ctx context.Context,
	base, apiKey string,
	options Options,
	rows []types.ModelInfoEntry,
	pausedRoutes map[string]bool,
) (*types.DiscoveryResult, error) {
	// Requested now and read after wildcard expansion, so it overlaps the catalog load, the version
	// probe and /v1/models instead of adding a round trip. Every return cancels the request and drains
	// it (deferred calls run last-first), so it never outlives a discovery that fails before reading it.
	groupCtx, cancelGroups := context.WithCancel(ctx)
	var groupFetch sync.WaitGroup
	defer groupFetch.Wait()
	defer cancelGroups()
	modelGroupRows := make(chan modelGroupRowsResult, 1)
	groupFetch.Go(func() {
		rows, err := fetchModelGroupRows(groupCtx, base, apiKey, options)
		modelGroupRows <- modelGroupRowsResult{rows, err}
	})
	var groups orderedGroups[types.ModelInfoEntry]
	for _, entry := range rows {
		// A route without a readable public name cannot be grouped or addressed.
		if entry.ModelName == "" {
			continue
		}
		groups.add(entry.ModelName, entry)
	}
	publicCatalog, err := loadDiscoveryPublicCatalog(ctx, options)
	if err != nil {
		return nil, err
	}
	// A wildcard route publishes nothing until `/v1/models` expands it, so only exact routes can call
	// for the proxy version this early.
	proxyVersionRead := false
	readProxyVersion := func() *proxyversion.Version {
		proxyVersionRead = true
		return ProbeProxyVersion(ctx, base, apiKey, options)
	}
	var versionGatedRoutes []string
	for _, route := range groups.routes {
		if !strings.Contains(route, "*") && publishesVersionGatedBehavior(groups.rows[route], publicCatalog, true) {
			versionGatedRoutes = append(versionGatedRoutes, route)
		}
	}
	var proxyVersion *proxyversion.Version
	if len(versionGatedRoutes) > 0 {
		proxyVersion = readProxyVersion()
	}
	ambiguousRoutes, conflictingFamilyRoutes, withheldRepairRoutes := &routeCollector{}, &routeCollector{}, &routeCollector{}
	var incompatibleModeRoutes []string
	defaultedContextRoutes := map[string]bool{}
	reducedGroups := make([]reducedGroup, 0, len(groups.routes))
	for _, route := range groups.routes {
		group := groups.rows[route]
		if modelgroups.HasMixedIncompatibleDeploymentModes(group) {
			incompatibleModeRoutes = append(incompatibleModeRoutes, route)
		}
		families := make([]modelgroups.FamilyEvidence, len(group))
		for i, entry := range group {
			families[i] = deploymentFamily(entry)
		}
		reducedGroups = append(reducedGroups, reducedGroup{
			route: route,
			model: mapFromModelInfoGroup(group, publicCatalog, &groupOptions{
				ambiguousRoutes:         ambiguousRoutes,
				conflictingFamilyRoutes: conflictingFamilyRoutes,
				withheldRepairRoutes:    withheldRepairRoutes,
				defaultedContextRoutes:  defaultedContextRoutes,
				proxyVersion:            proxyVersion,
				modelOverrides:          options.ModelOverrides,
			}),
			deploymentFamilies: families,
		})
	}
	models := []types.DiscoveredModel{}
	for _, group := range reducedGroups {
		if group.model != nil {
			models = append(models, *group.model)
		}
	}
	reportIncompatibleDeploymentModes(incompatibleModeRoutes, options)
	reportAmbiguousCatalogAuthority(ambiguousRoutes.list(), options)
	reportConflictingFamilyEvidence(conflictingFamilyRoutes.list(), options)
	reportWithheldToolRepair(withheldRepairRoutes.list(), options)

	// LiteLLM's /model/info does NOT expand wildcard model_name entries (e.g. "lemonade/*" backed by
	// model: openai/* + check_provider_endpoint: true) — it returns the literal wildcard only. The
	// discovered ids live in /v1/models instead. When /model/info contains any wildcard id, also query
	// /v1/models and merge the expanded (non-wildcard) entries in, dropping the raw wildcard row so it
	// doesn't surface as a phantom model choice.
	// Ref: docs.litellm.ai/docs/proxy/model_discovery
	var wildcardRoutes []reducedGroup
	for _, group := range reducedGroups {
		if strings.Contains(group.route, "*") {
			wildcardRoutes = append(wildcardRoutes, group)
		}
	}
	var listedIDs map[string]bool
	if len(wildcardRoutes) > 0 {
		var wildcards []wildcardSource
		var wildcardRows []types.ModelInfoEntry
		publishedWildcardIDs := map[string]bool{}
		for _, group := range wildcardRoutes {
			if group.model != nil {
				wildcards = append(wildcards, wildcardSource{model: *group.model, deploymentFamilies: group.deploymentFamilies})
				publishedWildcardIDs[group.model.ID] = true
			}
			wildcardRows = append(wildcardRows, groups.rows[group.route]...)
		}
		// Exact exclusions are bounded to the same public id: `/v1/models` lacks deployment identity,
		// so a differently named id for that deployment is unknowable.
		droppedExactIDs := map[string]bool{}
		var droppedWildcards []string
		for _, group := range reducedGroups {
			if group.model != nil {
				continue
			}
			if strings.Contains(group.route, "*") {
				droppedWildcards = append(droppedWildcards, group.route)
			} else {
				droppedExactIDs[group.route] = true
			}
		}
		// A wildcard row is not addressable. Remove it before expansion so a failed `/v1/models` request
		// cannot leak the literal wildcard into the selector.
		models = slices.DeleteFunc(models, func(model types.DiscoveredModel) bool { return strings.Contains(model.ID, "*") })
		options.progress("/model/info has wildcard entries, expanding via /v1/models...")
		listResult, err := FetchJSON[looseRows](ctx, base+"/v1/models", apiKey, options)
		if err != nil {
			return nil, err
		}
		listedIDs = listedModelIDs(listResult)
		if listResult.OK && len(wildcards) > 0 {
			seen := map[string]bool{}
			for _, model := range models {
				seen[model.ID] = true
			}
			var candidates []types.ModelsListEntry
			for _, entry := range modelsListEntries(listResult.Data.Data) {
				id := entry.ID
				if !seen[id] && !droppedExactIDs[id] &&
					!slices.ContainsFunc(droppedWildcards, func(route string) bool { return WildcardMatches(route, id) }) {
					candidates = append(candidates, entry)
				}
			}
			sources := wildcards
			expansionAwaitsProxyVersion := false
			for _, entry := range candidates {
				if entry.ID == "" || strings.Contains(entry.ID, "*") {
					continue
				}
				parents := selectedWildcardRows(entry.ID, wildcardRows, publishedWildcardIDs)
				if parents != nil && publishesVersionGatedBehavior(parents, publicCatalog, true) {
					versionGatedRoutes = append(versionGatedRoutes, entry.ID)
					expansionAwaitsProxyVersion = true
				}
			}
			if !proxyVersionRead && expansionAwaitsProxyVersion {
				proxyVersion = readProxyVersion()
				// The parents were reduced before the version was known; an expansion must inherit from
				// parents reduced under the version it is published with.
				sources = nil
				for _, group := range wildcardRoutes {
					if model := mapFromModelInfoGroup(groups.rows[group.route], publicCatalog, &groupOptions{proxyVersion: proxyVersion, modelOverrides: options.ModelOverrides}); model != nil {
						sources = append(sources, wildcardSource{model: *model, deploymentFamilies: group.deploymentFamilies})
					}
				}
			}
			for _, entry := range candidates {
				expanded := mapFromWildcardExpansion(entry, sources, withheldRepairRoutes)
				if expanded == nil {
					continue
				}
				if evidenced := applyWildcardEvidence(*expanded, wildcardRows, publishedWildcardIDs, publicCatalog, proxyVersion, options.ModelOverrides); evidenced != nil {
					models = append(models, *evidenced)
				}
			}
		}
	}
	// Routing groups are callable model names that `/model/info` omits. Their merged rows are
	// read last so wildcard ids and exact routes already published keep their own models.
	routes := map[string]bool{}
	for _, route := range groups.routes {
		routes[route] = true
	}
	wildcardRouteNames := make([]string, 0)
	seenWildcardRoutes := map[string]bool{}
	addWildcardRoute := func(route string) {
		if strings.Contains(route, "*") && !seenWildcardRoutes[route] {
			seenWildcardRoutes[route] = true
			wildcardRouteNames = append(wildcardRouteNames, route)
		}
	}
	for _, group := range reducedGroups {
		addWildcardRoute(group.route)
	}
	// A fully paused wildcard publishes nothing, so ids from it stay out even when
	// `/model_group/info` lists them.
	for route := range pausedRoutes {
		addWildcardRoute(route)
	}
	existingIDs := map[string]bool{}
	for _, model := range models {
		existingIDs[model.ID] = true
	}
	groupRows := <-modelGroupRows
	if groupRows.err != nil {
		return nil, groupRows.err
	}
	known := routingGroupKnown{
		routes:         routes,
		pausedRoutes:   pausedRoutes,
		wildcardRoutes: wildcardRouteNames,
		existingIDs:    existingIDs,
	}
	routingGroups := discoverRoutingGroups(groupRows.rows, known, proxyVersion)
	// `/model_group/info` answers a proxy admin with every group on the proxy, whatever the key's
	// team may call, so a row is published only when `/v1/models` lists it for the same credential.
	// That list is asked for only when a row is left to check, and an unreadable one publishes none.
	if len(routingGroups) > 0 && listedIDs == nil {
		listResult, err := FetchJSON[looseRows](ctx, base+"/v1/models", apiKey, options)
		if err == nil {
			listedIDs = listedModelIDs(listResult)
		} else if ctx.Err() != nil {
			return nil, ctx.Err()
		}
	}
	listed := func(groups []types.DiscoveredModel) []types.DiscoveredModel {
		return slices.DeleteFunc(groups, func(model types.DiscoveredModel) bool { return !listedIDs[model.ID] })
	}
	routingGroups = listed(routingGroups)
	// A group that drops tool-request reasoning only for want of a proxy that bridges it depends on
	// the version like the routes above, and asks for it only when nothing has yet.
	var bridgeGatedGroups []string
	for _, model := range routingGroups {
		if model.LiteLLMPolicy != nil && model.LiteLLMPolicy.DropToolReasoning {
			bridgeGatedGroups = append(bridgeGatedGroups, model.ID)
		}
	}
	versionGatedRoutes = append(versionGatedRoutes, bridgeGatedGroups...)
	if !proxyVersionRead && len(bridgeGatedGroups) > 0 {
		proxyVersion = readProxyVersion()
		routingGroups = listed(discoverRoutingGroups(groupRows.rows, known, proxyVersion))
	}
	models = append(models, routingGroups...)
	if verboseDiscovery() {
		routingGroupIDs := make([]string, 0, len(routingGroups))
		for _, model := range routingGroups {
			routingGroupIDs = append(routingGroupIDs, model.ID)
		}
		reportRoutingGroupMergedMetadata(routingGroupIDs, options)
	}
	reportWithheldToolRepair(withheldRepairRoutes.list(), options)
	if proxyVersion == nil {
		reportUnreadProxyVersion(versionGatedRoutes, options)
	}
	models = deduplicateModels(models)
	if verboseDiscovery() {
		var defaultedWildcards []reducedGroup
		for _, group := range wildcardRoutes {
			if defaultedContextRoutes[group.route] {
				defaultedWildcards = append(defaultedWildcards, group)
			}
		}
		// Exact routes override wildcard templates; a tighter measured parent can also win.
		var defaulted []string
		for _, model := range models {
			var isDefaulted bool
			if _, exact := groups.rows[model.ID]; exact {
				isDefaulted = defaultedContextRoutes[model.ID]
			} else {
				isDefaulted = slices.ContainsFunc(defaultedWildcards, func(group reducedGroup) bool {
					return group.model != nil && group.model.ContextWindow == model.ContextWindow && WildcardMatches(group.route, model.ID)
				})
			}
			if isDefaulted {
				defaulted = append(defaulted, jsonString(model.ID))
			}
		}
		reportDefaultedContext(defaulted, options)
	}
	return &types.DiscoveryResult{Source: types.SourceModelInfo, Models: models, ProxyVersion: proxyVersion}, nil
}

// healthDeployment is one /health endpoint with the /model/info detail correlated to it.
type healthDeployment struct {
	entry      types.ModelInfoEntry
	denyLevels bool
	synthetic  bool
}

// healthDeploymentFor is healthDeployment; nil means the endpoint names no route.
func healthDeploymentFor(detail *types.ModelInfoEntry, fallbackRoute, deploymentID string) *healthDeployment {
	detailRoute := ""
	if detail != nil {
		detailRoute = strings.TrimSpace(detail.ModelName)
	}
	// /health exposes backend litellm_params.model values. Correlated detail owns the public
	// model_name; the health value is only a fallback when detail lacks it.
	route := detailRoute
	if route == "" {
		route = strings.TrimSpace(fallbackRoute)
	}
	if route == "" {
		return nil
	}
	if detail == nil {
		mode := "chat"
		if catalogModel := findCatalogModel(route, ""); catalogModel != nil && catalogModel.API == ai.APIOpenAIResponses {
			mode = "responses"
		}
		details := &types.ModelInfoDetails{Mode: &mode}
		if deploymentID != "" {
			details.ID = deploymentID
		}
		return &healthDeployment{
			entry: types.ModelInfoEntry{ModelName: route, ModelInfo: details},
			// The route name authorizes nothing but transport, which the Pi catalog supplies for this
			// evidence-free entry. Levels stay denied and no catalog metadata is granted.
			denyLevels: true,
			synthetic:  true,
		}
	}
	entry := *detail
	entry.ModelName = route
	details := types.ModelInfoDetails{}
	if detail.ModelInfo != nil {
		details = *detail.ModelInfo
	}
	if strings.TrimSpace(details.ID) == "" && deploymentID != "" {
		details.ID = deploymentID
	}
	entry.ModelInfo = &details
	return &healthDeployment{
		entry: entry,
		// Detail without a public route cannot authorize selectable levels.
		denyLevels: detailRoute == "",
		synthetic:  false,
	}
}

func discoverFromHealth(ctx context.Context, base, apiKey string, options Options) ([]types.DiscoveredModel, error) {
	options.progress("Querying /health endpoint...")
	healthResult, err := FetchJSON[looseRows](ctx, base+"/health", apiKey, options)
	// Not JSON is a reverse proxy's own web page: no answer from LiteLLM, and it must not hide why `/v1/models` failed.
	if err != nil && !errors.Is(err, errNotJSON) {
		return nil, err
	}
	if !healthResult.OK {
		return nil, nil
	}
	type endpoint struct{ model, modelID string }
	var endpoints []endpoint
	for _, row := range healthResult.Data.HealthyEndpoints {
		candidate := endpoint{model: looseString(row, "model"), modelID: looseString(row, "model_id")}
		if strings.TrimSpace(candidate.model) != "" || strings.TrimSpace(candidate.modelID) != "" {
			endpoints = append(endpoints, candidate)
		}
	}
	options.progress(fmt.Sprintf("Discovered %d model endpoints, fetching details...", len(endpoints)))

	var (
		mu        sync.Mutex
		completed int
		next      int
		firstErr  error
	)
	deployments := make([]*healthDeployment, len(endpoints))
	workerCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	worker := func() {
		for {
			mu.Lock()
			if next >= len(endpoints) || firstErr != nil {
				mu.Unlock()
				return
			}
			index := next
			next++
			mu.Unlock()

			current := endpoints[index]
			route := strings.TrimSpace(current.model)
			deploymentID := strings.TrimSpace(current.modelID)
			var detail *types.ModelInfoEntry
			if deploymentID != "" {
				infoResult, err := FetchJSON[types.ModelInfoResponse](
					workerCtx, base+"/model/info?litellm_model_id="+encodeURIComponent(deploymentID), apiKey, options)
				if err != nil {
					mu.Lock()
					if firstErr == nil {
						firstErr = err
						cancel()
					}
					mu.Unlock()
					return
				}
				if infoResult.OK && len(infoResult.Data.Data) > 0 {
					detail = &infoResult.Data.Data[0]
				}
			}
			mu.Lock()
			completed++
			if completed%10 == 0 || completed == len(endpoints) {
				options.progress(fmt.Sprintf("Fetched %d/%d models...", completed, len(endpoints)))
			}
			if !isPaused(detail) {
				deployments[index] = healthDeploymentFor(detail, route, deploymentID)
			}
			mu.Unlock()
		}
	}
	var workers sync.WaitGroup
	for range min(healthDetailConcurrency, len(endpoints)) {
		workers.Add(1)
		go func() {
			defer workers.Done()
			worker()
		}()
	}
	workers.Wait()
	if firstErr != nil {
		if ctx.Err() != nil {
			return nil, context.Cause(ctx)
		}
		return nil, firstErr
	}

	var groups orderedGroups[healthDeployment]
	anyDetailed := false
	for _, deployment := range deployments {
		if deployment == nil || deployment.entry.ModelName == "" {
			continue
		}
		anyDetailed = anyDetailed || !deployment.synthetic
		groups.add(deployment.entry.ModelName, *deployment)
	}
	// TypeScript tests `deployments.some(d => d && !d.synthetic)` over all deployments, including ones
	// without a route; a deployment always has a route, so the two agree.
	var publicCatalog catalog.PublicCatalog
	if anyDetailed {
		publicCatalog, err = loadDiscoveryPublicCatalog(ctx, options)
		if err != nil {
			return nil, err
		}
	}
	entriesOf := func(group []healthDeployment) []types.ModelInfoEntry {
		entries := make([]types.ModelInfoEntry, len(group))
		for i, deployment := range group {
			entries[i] = deployment.entry
		}
		return entries
	}
	var versionGatedRoutes []string
	for _, route := range groups.routes {
		// Health discovery never selects Messages, so only Responses can await the version.
		if publishesVersionGatedBehavior(entriesOf(groups.rows[route]), publicCatalog, false) {
			versionGatedRoutes = append(versionGatedRoutes, route)
		}
	}
	var proxyVersion *proxyversion.Version
	if len(versionGatedRoutes) > 0 {
		proxyVersion = ProbeProxyVersion(ctx, base, apiKey, options)
	}
	if proxyVersion == nil {
		reportUnreadProxyVersion(versionGatedRoutes, options)
	}
	var incompatibleModeRoutes []string
	ambiguousRoutes, conflictingFamilyRoutes, withheldRepairRoutes := &routeCollector{}, &routeCollector{}, &routeCollector{}
	discovered := []types.DiscoveredModel{}
	for _, route := range groups.routes {
		group := groups.rows[route]
		entries := entriesOf(group)
		if modelgroups.HasMixedIncompatibleDeploymentModes(entries) {
			incompatibleModeRoutes = append(incompatibleModeRoutes, entries[0].ModelName)
		}
		var model *types.DiscoveredModel
		if !slices.ContainsFunc(group, func(deployment healthDeployment) bool { return !deployment.synthetic }) {
			model = mapFromModelsList(types.ModelsListEntry{ID: entries[0].ModelName})
		} else {
			model = mapFromModelInfoGroup(entries, publicCatalog, &groupOptions{
				ambiguousRoutes:         ambiguousRoutes,
				conflictingFamilyRoutes: conflictingFamilyRoutes,
				withheldRepairRoutes:    withheldRepairRoutes,
				denyLevels:              slices.ContainsFunc(group, func(deployment healthDeployment) bool { return deployment.denyLevels }),
				withholdMessages:        true,
				proxyVersion:            proxyVersion,
				modelOverrides:          options.ModelOverrides,
			})
		}
		if model != nil {
			discovered = append(discovered, *model)
		}
	}
	reportIncompatibleDeploymentModes(incompatibleModeRoutes, options)
	reportAmbiguousCatalogAuthority(ambiguousRoutes.list(), options)
	reportConflictingFamilyEvidence(conflictingFamilyRoutes.list(), options)
	reportWithheldToolRepair(withheldRepairRoutes.list(), options)
	reportWithheldToolRepairForModels(discovered, options)
	return discovered, nil
}

var uriComponentUnescaped = strings.NewReplacer("+", "%20", "%21", "!", "%27", "'", "%28", "(", "%29", ")", "%2A", "*")

// encodeURIComponent is the JavaScript function of the same name.
func encodeURIComponent(value string) string {
	return uriComponentUnescaped.Replace(url.QueryEscape(value))
}
