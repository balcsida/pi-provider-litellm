package discover

// Ports the "discoverModels routing groups via /model_group/info" describe block of
// tests/discover.test.ts.

import (
	"context"
	"errors"
	"net/http"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Pi-in-Go/PiG/ai"
	"github.com/balcsida/pi-provider-litellm/pig/extensions/litellm/internal/types"
)

func modelByID(t *testing.T, models []types.DiscoveredModel, id string) types.DiscoveredModel {
	t.Helper()
	for _, model := range models {
		if model.ID == id {
			return model
		}
	}
	t.Fatalf("model %q not found in %+v", id, models)
	return types.DiscoveredModel{}
}

func TestRoutingGroups_PublishesAGroupThatModelInfoOmits(t *testing.T) {
	result, _ := fbDiscover(t, map[string]http.HandlerFunc{
		// claude-quality's tool-request reasoning depends on the version.
		fbVersionProbe: fbVersionReply(""),
		"/model/info": fbData(
			`{"model_name":"claude-fast","litellm_params":{"model":"anthropic/claude-haiku-4-5"},"model_info":{"mode":"chat"}}`),
		"/v1/models": fbListed("claude-fast", "claude-quality"),
		"/model_group/info": fbData(
			`{"model_group":"claude-fast","mode":"chat","supported_endpoints":["/v1/chat/completions"]}`,
			`{"model_group":"claude-quality","mode":"chat",`+
				`"supported_endpoints":["/v1/chat/completions","/v1/completions"],`+
				`"max_input_tokens":200000,"max_output_tokens":64000,`+
				`"supports_reasoning":true,"supports_vision":true,`+
				`"supported_openai_params":["reasoning_effort"],`+
				`"supported_reasoning_efforts":["low","medium","high"],`+
				`"input_cost_per_token":0.000003,"output_cost_per_token":0.000015,`+
				`"deployment_pricing":[`+
				`{"provider":"anthropic","costs":{"input_cost_per_token":0.000003,"output_cost_per_token":0.000015,`+
				`"cache_read_input_token_cost":0.0000003,"cache_creation_input_token_cost":0.00000375}},`+
				`{"provider":"openai","costs":{"input_cost_per_token":0.000001,"output_cost_per_token":0.000002,`+
				`"cache_read_input_token_cost":0.0000001,"cache_creation_input_token_cost":0.000001}}]}`),
	})

	if len(result.Models) != 2 || result.Models[0].ID != "claude-fast" || result.Models[1].ID != "claude-quality" {
		t.Fatalf("models = %+v", result.Models)
	}
	group := result.Models[1]
	if group.Name != "claude-quality (incomplete metadata)" || group.API != ai.APIOpenAICompletions ||
		!group.Reasoning ||
		len(group.Input) != 2 || group.Input[0] != "text" || group.Input[1] != "image" ||
		group.ContextWindow != 200_000 || group.MaxTokens != 64_000 ||
		group.Cost.Input != 3 || group.Cost.Output != 15 ||
		group.Cost.CacheRead != 0.3 || group.Cost.CacheWrite != 3.75 ||
		group.Compat == nil || group.Compat.SupportsStore == nil || *group.Compat.SupportsStore ||
		group.Compat.SupportsReasoningEffort == nil || !*group.Compat.SupportsReasoningEffort {
		t.Fatalf("model = %+v", group)
	}
	level := func(value string) *string { return &value }
	for name, want := range map[ai.ModelThinkingLevel]*string{
		ai.ThinkingOff:     nil,
		ai.ThinkingMinimal: nil,
		ai.ThinkingLow:     level("low"),
		ai.ThinkingMedium:  level("medium"),
		ai.ThinkingHigh:    level("high"),
		ai.ThinkingXHigh:   nil,
		ai.ThinkingMax:     nil,
	} {
		got, ok := group.ThinkingLevelMap[name]
		if !ok || (got == nil) != (want == nil) || (got != nil && *got != *want) {
			t.Fatalf("level %s = %v, want %v", name, got, want)
		}
	}
}

func TestRoutingGroups_WarnsWhenMergedMetadataIsApplied(t *testing.T) {
	routes := map[string]http.HandlerFunc{
		"/model/info": fbData(
			`{"model_name":"existing","litellm_params":{"model":"openai/gpt-4o"},"model_info":{"mode":"chat"}}`),
		"/v1/models": fbListed("existing", "merged-group"),
		"/model_group/info": fbData(
			`{"model_group":"merged-group","mode":"chat","max_input_tokens":200000,"supports_reasoning":true}`),
	}

	t.Run("stays quiet without LITELLM_VERBOSE_DISCOVERY", func(t *testing.T) {
		t.Setenv("LITELLM_VERBOSE_DISCOVERY", "")
		result, stderr := fbDiscover(t, routes)

		model := modelByID(t, result.Models, "merged-group")
		if model.ContextWindow != 200_000 || !model.Reasoning {
			t.Fatalf("model = %+v", model)
		}
		if joined := fbJoined(stderr); strings.Contains(joined, "merged /model_group/info limits and capabilities") {
			t.Fatalf("reports = %q", joined)
		}
	})

	t.Run("reports once with LITELLM_VERBOSE_DISCOVERY=1", func(t *testing.T) {
		t.Setenv("LITELLM_VERBOSE_DISCOVERY", "1")
		result, stderr := fbDiscover(t, routes)

		model := modelByID(t, result.Models, "merged-group")
		if model.ContextWindow != 200_000 || !model.Reasoning {
			t.Fatalf("model = %+v", model)
		}
		joined := fbJoined(stderr)
		if count := strings.Count(joined, "merged /model_group/info limits and capabilities"); count != 1 ||
			!strings.Contains(joined, "merged-group") {
			t.Fatalf("reports = %q", joined)
		}
	})
}

func TestRoutingGroups_KeepsExistingRoutesWildcardExpansionsAndPausedRoutesOut(t *testing.T) {
	result, _ := fbDiscover(t, map[string]http.HandlerFunc{
		"/model/info": fbData(
			`{"model_name":"existing","litellm_params":{"model":"openai/gpt-4o"},"model_info":{"mode":"chat"}}`,
			`{"model_name":"team/*","litellm_params":{"model":"openai/*"},"model_info":{"id":"wildcard","mode":"chat"}}`,
			`{"model_name":"paused","model_info":{"mode":"chat","blocked":true}}`),
		"/v1/models": fbListed("team/gpt-4o", "pooled"),
		"/model_group/info": fbData(
			`{"model_group":"existing","mode":"chat"}`,
			`{"model_group":"team/gpt-4o","mode":"chat"}`,
			`{"model_group":"team/*","mode":"chat"}`,
			`{"model_group":"paused","mode":"chat"}`,
			`{"model_group":"pooled","mode":"chat"}`),
	})

	var ids []string
	for _, model := range result.Models {
		ids = append(ids, model.ID)
	}
	want := []string{"existing", "team/gpt-4o", "pooled"}
	if len(ids) != len(want) {
		t.Fatalf("ids = %v", ids)
	}
	for index := range want {
		if ids[index] != want[index] {
			t.Fatalf("ids = %v", ids)
		}
	}
}

func TestRoutingGroups_PublishesAResponsesOnlyGroupOnResponses(t *testing.T) {
	result, _ := fbDiscover(t, map[string]http.HandlerFunc{
		"/model/info": fbData(
			`{"model_name":"gpt-4o","litellm_params":{"model":"openai/gpt-4o"},"model_info":{"mode":"chat"}}`),
		"/v1/models": fbListed("gpt-4o", "gpt-heavy", "gpt-mode-only", "gpt-response-reasoning"),
		"/model_group/info": fbData(
			`{"model_group":"gpt-4o","mode":"chat"}`,
			`{"model_group":"gpt-heavy","mode":"chat","supported_endpoints":["/v1/responses"]}`,
			`{"model_group":"gpt-mode-only","mode":"responses"}`,
			`{"model_group":"gpt-response-reasoning","mode":"chat","supported_endpoints":["/v1/responses"],`+
				`"supports_reasoning":true,"supported_openai_params":["reasoning_effort"]}`),
	})

	if model := modelByID(t, result.Models, "gpt-heavy"); model.API != ai.APIOpenAIResponses || model.Compat != nil {
		t.Fatalf("model = %+v", model)
	}
	// Older LiteLLM releases omit supported_endpoints from /model_group/info; an explicit
	// responses mode is the same transport evidence the deployment reducer honors.
	if model := modelByID(t, result.Models, "gpt-mode-only"); model.API != ai.APIOpenAIResponses || model.Compat != nil {
		t.Fatalf("model = %+v", model)
	}
	// Cache restore rebuilds Responses levels from this flag.
	model := modelByID(t, result.Models, "gpt-response-reasoning")
	if model.API != ai.APIOpenAIResponses || !model.LiteLLMResponsesReasoningControl {
		t.Fatalf("model = %+v", model)
	}
	if got, want := model.ThinkingLevelMap[ai.ThinkingLow], "low"; got == nil || *got != want {
		t.Fatalf("low = %v, want %q", got, want)
	}
	if got := model.ThinkingLevelMap[ai.ThinkingMax]; got != nil {
		t.Fatalf("max = %v, want denied", *got)
	}
	// No declared effort list: Responses spells off as `none`, as for a deployment.
	if got := model.ThinkingLevelMap[ai.ThinkingOff]; got == nil || *got != "none" {
		t.Fatalf("off = %v, want none", got)
	}
	if model.LiteLLMPolicy != nil {
		t.Fatalf("policy = %+v", model.LiteLLMPolicy)
	}
}

func TestRoutingGroups_SkipsANullRowAndKeepsAValidSibling(t *testing.T) {
	result, _ := fbDiscover(t, map[string]http.HandlerFunc{
		"/model/info": fbData(
			`{"model_name":"existing","litellm_params":{"model":"openai/gpt-4o"},"model_info":{"mode":"chat"}}`),
		"/v1/models":        fbListed("existing", "after-null"),
		"/model_group/info": fbOK(`{"data":[null,{"model_group":"after-null","mode":"chat"}]}`),
	})

	var ids []string
	for _, model := range result.Models {
		ids = append(ids, model.ID)
	}
	if len(ids) != 2 || ids[0] != "existing" || ids[1] != "after-null" {
		t.Fatalf("ids = %v", ids)
	}
}

func TestRoutingGroups_TreatsAnEmptyReasoningEffortListAsNoSelectableLevels(t *testing.T) {
	result, _ := fbDiscover(t, map[string]http.HandlerFunc{
		fbVersionProbe: fbVersionReply(""),
		"/model/info": fbData(
			`{"model_name":"existing","litellm_params":{"model":"openai/gpt-4o"},"model_info":{"mode":"chat"}}`),
		"/v1/models": fbListed("existing", "empty-efforts"),
		"/model_group/info": fbData(
			`{"model_group":"empty-efforts","mode":"chat","supports_reasoning":true,` +
				`"supported_openai_params":["reasoning_effort"],"supported_reasoning_efforts":[]}`),
	})

	model := modelByID(t, result.Models, "empty-efforts")
	if !model.Reasoning || model.Compat == nil || model.Compat.SupportsReasoningEffort == nil ||
		!*model.Compat.SupportsReasoningEffort {
		t.Fatalf("model = %+v", model)
	}
	for _, level := range []ai.ModelThinkingLevel{
		ai.ThinkingOff, ai.ThinkingMinimal, ai.ThinkingLow, ai.ThinkingMedium,
		ai.ThinkingHigh, ai.ThinkingXHigh, ai.ThinkingMax,
	} {
		if value, ok := model.ThinkingLevelMap[level]; !ok || value != nil {
			t.Fatalf("level %s = %v (present %v), want denied", level, value, ok)
		}
	}
}

func TestRoutingGroups_KeepsIDsExpandedFromAFullyPausedWildcardOut(t *testing.T) {
	result, _ := fbDiscover(t, map[string]http.HandlerFunc{
		"/model/info": fbData(
			`{"model_name":"existing","litellm_params":{"model":"openai/gpt-4o"},"model_info":{"mode":"chat"}}`,
			`{"model_name":"team/*","litellm_params":{"model":"openai/*"},"model_info":{"mode":"chat","blocked":true}}`),
		"/model_group/info": fbData(`{"model_group":"team/gpt-4o","mode":"chat"}`),
	})

	if len(result.Models) != 1 || result.Models[0].ID != "existing" {
		t.Fatalf("models = %+v", result.Models)
	}
}

func TestRoutingGroups_IgnoresAMalformedModelGroupInfoEnvelope(t *testing.T) {
	for name, body := range map[string]string{
		"null data":   `{"data":null}`,
		"object data": `{"data":{}}`,
		"null body":   `null`,
		"null row":    `{"data":[null]}`,
	} {
		t.Run(name, func(t *testing.T) {
			result, _ := fbDiscover(t, map[string]http.HandlerFunc{
				"/model/info": fbData(
					`{"model_name":"gpt-4o","litellm_params":{"model":"openai/gpt-4o"},"model_info":{"mode":"chat"}}`),
				"/model_group/info": fbOK(body),
			})

			if result.Source != types.SourceModelInfo || len(result.Models) != 1 || result.Models[0].ID != "gpt-4o" {
				t.Fatalf("result = %+v", result)
			}
		})
	}
}

func TestRoutingGroups_PropagatesCallerCancellation(t *testing.T) {
	options, _ := testOptions(t)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	_, err := fetchModelGroupRows(ctx, "http://127.0.0.1:1", "sk-test", options)

	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v", err)
	}
}

func TestRoutingGroups_WithholdsUnsupportedModesAndGroupsWithNoUsableEndpoint(t *testing.T) {
	result, _ := fbDiscover(t, map[string]http.HandlerFunc{
		"/model/info": fbData(
			`{"model_name":"bad-route","litellm_params":{"model":"openai/x"},"model_info":{"mode":"embedding"}}`),
		"/model_group/info": fbData(
			`{"model_group":"bad-route","mode":"chat"}`,
			`{"model_group":"team-embed","mode":"embedding"}`,
			`{"model_group":"team-other","mode":"chat","supported_endpoints":["/v1/embeddings"]}`),
	})

	if len(result.Models) != 0 || result.Source != types.SourceModelInfo {
		t.Fatalf("result = %+v", result)
	}
}

func TestRoutingGroups_LeavesDiscoveryUnchangedWhenDeniedOrUnreachable(t *testing.T) {
	info := fbData(`{"model_name":"gpt-4o","litellm_params":{"model":"openai/gpt-4o"},"model_info":{"mode":"chat"}}`)
	denied := fbStatus(403)
	unreachable := func(http.ResponseWriter, *http.Request) { panic(http.ErrAbortHandler) }

	for name, groupInfo := range map[string]http.HandlerFunc{"denied": denied, "unreachable": unreachable} {
		t.Run(name, func(t *testing.T) {
			result, _ := fbDiscover(t, map[string]http.HandlerFunc{
				"/model/info":       info,
				"/model_group/info": groupInfo,
			})

			if result.Source != types.SourceModelInfo || len(result.Models) != 1 || result.Models[0].ID != "gpt-4o" {
				t.Fatalf("result = %+v", result)
			}
		})
	}
}

func TestRoutingGroups_PublishesOnlyTheGroupRowsV1ModelsListsForTheSameCredential(t *testing.T) {
	// LiteLLM answers a proxy admin's `/model_group/info` with every group on the proxy, including
	// the ones the key's team may not call.
	result, _ := fbDiscover(t, map[string]http.HandlerFunc{
		"/model/info": fbData(
			`{"model_name":"direct","litellm_params":{"model":"openai/gpt-4o"},"model_info":{"mode":"chat"}}`),
		"/v1/models": fbListed("direct", "visible-group"),
		"/model_group/info": fbData(
			`{"model_group":"direct","mode":"chat"}`,
			`{"model_group":"visible-group","mode":"chat","max_input_tokens":200000}`,
			`{"model_group":"unlisted-group","mode":"chat","max_input_tokens":200000}`),
	})

	fbExpectStrings(t, fbIDs(result.Models), "direct", "visible-group")
	if got := result.Models[1].ContextWindow; got != 200_000 {
		t.Fatalf("context window = %d", got)
	}
}

func TestRoutingGroups_PublishesNoGroupRowWhenV1ModelsIsDeniedMalformedOrUnreachable(t *testing.T) {
	for name, list := range map[string]http.HandlerFunc{
		"denied":      fbStatus(403),
		"null data":   fbOK(`{"data":null}`),
		"null body":   fbOK(`null`),
		"unreachable": func(http.ResponseWriter, *http.Request) { panic(http.ErrAbortHandler) },
	} {
		t.Run(name, func(t *testing.T) {
			result, _ := fbDiscover(t, map[string]http.HandlerFunc{
				"/model/info": fbData(
					`{"model_name":"gpt-4o","litellm_params":{"model":"openai/gpt-4o"},"model_info":{"mode":"chat"}}`),
				"/v1/models":        list,
				"/model_group/info": fbData(`{"model_group":"pooled","mode":"chat"}`),
			})

			if result.Source != types.SourceModelInfo {
				t.Fatalf("source = %v", result.Source)
			}
			fbExpectStrings(t, fbIDs(result.Models), "gpt-4o")
		})
	}
}

func TestRoutingGroups_AsksV1ModelsOnlyWhenAGroupRowIsLeftToCheck(t *testing.T) {
	_, proxy, _ := fbDiscoverProxy(t, map[string]http.HandlerFunc{
		"/model/info": fbData(
			`{"model_name":"existing","litellm_params":{"model":"openai/gpt-4o"},"model_info":{"mode":"chat"}}`),
		"/v1/models": fbListed("existing"),
		"/model_group/info": fbData(
			`{"model_group":"existing","mode":"chat"}`,
			`{"model_group":"team-embed","mode":"embedding"}`),
	})

	if got := fbCount(proxy.Requests(), "/v1/models"); got != 0 {
		t.Fatalf("/v1/models requests = %d", got)
	}
}

func TestRoutingGroups_PricesAnOmittedCacheRateAtTheEntryInputRate(t *testing.T) {
	result, _ := fbDiscover(t, map[string]http.HandlerFunc{
		"/model/info": fbData(
			`{"model_name":"gpt-4o","litellm_params":{"model":"openai/gpt-4o"},"model_info":{"mode":"chat"}}`),
		"/v1/models": fbListed("gpt-4o", "pooled", "unpriced"),
		"/model_group/info": fbData(
			`{"model_group":"gpt-4o","mode":"chat"}`,
			// LiteLLM reports no top-level cache rate; a stray one is not read.
			`{"model_group":"pooled","mode":"chat","cache_read_input_token_cost":0.000009,"deployment_pricing":[`+
				`{"provider":"openai","costs":{"input_cost_per_token":0.000001,"output_cost_per_token":0.000002,`+
				`"cache_read_input_token_cost":0.0000001}},`+
				`{"provider":"anthropic","costs":{"input_cost_per_token":0.000003}}]}`,
			`{"model_group":"unpriced","mode":"chat","deployment_pricing":[`+
				`{"provider":"openai","costs":{"input_cost_per_token":0.000001}},`+
				`{"provider":"anthropic","costs":{"output_cost_per_token":0.000002}}]}`),
	})

	// The anthropic entry omits its cache rates, which LiteLLM bills at its input rate.
	group := modelByID(t, result.Models, "pooled")
	if group.Cost.Input != 3 || group.Cost.Output != 0 || group.Cost.CacheRead != 3 || group.Cost.CacheWrite != 3 {
		t.Fatalf("cost = %+v", group.Cost)
	}
	unpriced := modelByID(t, result.Models, "unpriced")
	if unpriced.Cost.Input != 0 || unpriced.Cost.Output != 0 || unpriced.Cost.CacheRead != 0 || unpriced.Cost.CacheWrite != 0 {
		t.Fatalf("cost = %+v", unpriced.Cost)
	}
}

func TestRoutingGroups_KeepsOffAndStandardLevelsWithoutADeclaredList(t *testing.T) {
	result, _ := fbDiscover(t, map[string]http.HandlerFunc{
		fbVersionProbe: fbVersionReply(""),
		"/model/info": fbData(
			`{"model_name":"existing","litellm_params":{"model":"openai/gpt-4o"},"model_info":{"mode":"chat"}}`),
		"/v1/models": fbListed("existing", "pooled"),
		"/model_group/info": fbData(
			`{"model_group":"pooled","mode":"chat","supported_endpoints":["/v1/chat/completions","/v1/responses"],` +
				`"supports_reasoning":true,"supported_openai_params":["reasoning_effort","tools"],"supported_reasoning_efforts":null}`),
	})

	pooled := modelByID(t, result.Models, "pooled")
	if pooled.API != ai.APIOpenAICompletions || len(pooled.ThinkingLevelMap) != 2 {
		t.Fatalf("model = %+v", pooled)
	}
	for _, level := range []ai.ModelThinkingLevel{ai.ThinkingXHigh, ai.ThinkingMax} {
		if value, ok := pooled.ThinkingLevelMap[level]; !ok || value != nil {
			t.Fatalf("level %s = %v (present %v), want denied", level, value, ok)
		}
	}
	// The same evidence on a `/model/info` deployment offers these levels, and so does the cache.
	want := []ai.ModelThinkingLevel{ai.ThinkingOff, ai.ThinkingMinimal, ai.ThinkingLow, ai.ThinkingMedium, ai.ThinkingHigh}
	if got := fbSupportedLevels(pooled); !slices.Equal(got, want) {
		t.Fatalf("levels = %v, want %v", got, want)
	}
	if got := fbSupportedLevels(EnrichCachedModel(pooled)); !slices.Equal(got, want) {
		t.Fatalf("cached levels = %v, want %v", got, want)
	}
}

func TestRoutingGroups_DoesNotPublishTheA2AAgentsModelGroupInfoLists(t *testing.T) {
	result, _ := fbDiscover(t, map[string]http.HandlerFunc{
		"/model/info": fbData(
			`{"model_name":"existing","litellm_params":{"model":"openai/gpt-4o"},"model_info":{"mode":"chat"}}`),
		"/v1/models": fbListed("existing", "a2a/helper", "key-alias"),
		"/model_group/info": fbData(
			`{"model_group":"a2a/helper","mode":"chat","providers":["a2a"]}`,
			`{"model_group":"key-alias","mode":"chat","providers":["openai"]}`),
	})

	fbExpectStrings(t, fbIDs(result.Models), "existing", "key-alias")
}

// Go-only: PORTING.md requires the background request to be cancelled and drained, not left to its timeout.
func TestRoutingGroups_CancelsTheGroupRequestWhenDiscoveryFailsBeforeReadingIt(t *testing.T) {
	started, cancelled := make(chan struct{}), make(chan struct{})
	base := mockEndpoints(t, map[string]http.HandlerFunc{
		"/model/info": fbData(
			`{"model_name":"team/*","litellm_params":{"model":"openai/*"},"model_info":{"id":"wildcard","mode":"chat"}}`),
		"/v1/models": func(w http.ResponseWriter, r *http.Request) {
			// Fail discovery only once the group request is in flight, so its cancellation is observable.
			select {
			case <-started:
			case <-time.After(2 * time.Second):
				t.Error("/model_group/info was not requested while /v1/models was pending")
			}
			fbDropConnection(w, r)
		},
		"/model_group/info": func(_ http.ResponseWriter, r *http.Request) {
			close(started)
			<-r.Context().Done()
			close(cancelled)
		},
	})
	options, _ := testOptions(t)

	if _, err := DiscoverModels(context.Background(), base, "sk-test", options); err == nil {
		t.Fatal("discovery succeeded despite the failed /v1/models request")
	}
	select {
	case <-cancelled:
	case <-time.After(2 * time.Second):
		t.Fatal("/model_group/info request outlived the failed discovery")
	}
}

func TestRoutingGroups_RequestsModelGroupInfoAlongsideWildcardExpansion(t *testing.T) {
	groupsRequested := make(chan struct{})
	var once sync.Once
	result, proxy, _ := fbDiscoverProxy(t, map[string]http.HandlerFunc{
		"/model/info": fbData(
			`{"model_name":"team/*","litellm_params":{"model":"openai/*"},"model_info":{"id":"wildcard","mode":"chat"}}`),
		"/v1/models": func(w http.ResponseWriter, r *http.Request) {
			// A discovery that asked for the group rows only after this answer would never get them here.
			select {
			case <-groupsRequested:
			case <-time.After(2 * time.Second):
				t.Error("/model_group/info was not requested while /v1/models was pending")
			}
			fbListed("team/gpt-4o", "pooled")(w, r)
		},
		"/model_group/info": func(w http.ResponseWriter, r *http.Request) {
			once.Do(func() { close(groupsRequested) })
			fbData(`{"model_group":"pooled","mode":"chat"}`)(w, r)
		},
	})

	fbExpectStrings(t, fbIDs(result.Models), "team/gpt-4o", "pooled")
	// The expansion's list also decides which group rows are published.
	if got := fbCount(proxy.Requests(), "/v1/models"); got != 1 {
		t.Fatalf("/v1/models requests = %d", got)
	}
}
