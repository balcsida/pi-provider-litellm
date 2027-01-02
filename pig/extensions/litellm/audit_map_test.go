package litellm

// Pins what SECURITY.md "PiG port" describes: the modules the shipped source imports and every call
// that sends a request, listens, starts a process or writes to disk. A change here means that section
// needs the same change. The URL inside an existing call is not checked.

import (
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"
)

// auditCalls names, per imported package, the functions that count and what SECURITY.md calls them.
var auditCalls = map[string]struct {
	kind  string
	match func(name string) bool
}{
	"net/http": {"network request", func(name string) bool {
		return strings.HasPrefix(name, "NewRequest") || name == "Get" || name == "Post" || name == "PostForm" || name == "Head"
	}},
	"net": {"listener or dial", func(name string) bool {
		return strings.HasPrefix(name, "Listen") || strings.HasPrefix(name, "Dial")
	}},
	"os/exec": {"process start", func(string) bool { return true }},
	"os": {"disk write", func(name string) bool {
		switch name {
		case "WriteFile", "Create", "CreateTemp", "OpenFile", "Rename", "Remove", "RemoveAll",
			"Mkdir", "MkdirAll", "MkdirTemp", "Chmod", "Symlink", "Link", "Truncate":
			return true
		}
		return false
	}},
}

func TestAuditMap(t *testing.T) {
	const module = "github.com/balcsida/pi-provider-litellm/pig/extensions/litellm"
	sites := map[string]map[string]int{}
	external := map[string]bool{}
	fileSet := token.NewFileSet()
	err := filepath.WalkDir(".", func(path string, entry fs.DirEntry, err error) error {
		if err != nil || entry.IsDir() || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
			return err
		}
		file, err := parser.ParseFile(fileSet, path, nil, 0)
		if err != nil {
			return err
		}
		watched := map[string]string{}
		for _, spec := range file.Imports {
			imported, _ := strconv.Unquote(spec.Path.Value)
			if first, _, _ := strings.Cut(imported, "/"); strings.Contains(first, ".") && !strings.HasPrefix(imported, module) {
				external[imported] = true
			}
			if _, ok := auditCalls[imported]; ok {
				name := imported[strings.LastIndex(imported, "/")+1:]
				if spec.Name != nil {
					name = spec.Name.Name
				}
				watched[name] = imported
			}
		}
		ast.Inspect(file, func(node ast.Node) bool {
			call, ok := node.(*ast.CallExpr)
			if !ok {
				return true
			}
			selector, ok := call.Fun.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			// Obj is nil for a package name and set for a local variable that shadows one.
			if receiver, ok := selector.X.(*ast.Ident); ok && receiver.Obj == nil {
				if audit, ok := auditCalls[watched[receiver.Name]]; ok && audit.match(selector.Sel.Name) {
					if sites[audit.kind] == nil {
						sites[audit.kind] = map[string]int{}
					}
					sites[audit.kind][filepath.ToSlash(path)]++
				}
			}
			return true
		})
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}

	wantExternal := map[string]bool{
		"github.com/Pi-in-Go/PiG/ai":             true,
		"github.com/Pi-in-Go/PiG/extensions/sdk": true,
	}
	if !reflect.DeepEqual(external, wantExternal) {
		t.Errorf("imports outside the standard library and this module = %v, want %v", external, wantExternal)
	}
	wantSites := map[string]map[string]int{
		"network request": {
			"gcloud.go": 1, "internal/catalog/catalog.go": 1, "internal/discover/fetch.go": 1,
			"mcp.go": 2, "oauth.go": 2, "skills.go": 1,
		},
		"listener or dial": {"oauth.go": 1},
		"process start":    {"settings.go": 1},
		"disk write":       {"internal/catalog/catalog.go": 4, "policies.go": 4},
	}
	if !reflect.DeepEqual(sites, wantSites) {
		t.Errorf("call sites = %v, want %v", sites, wantSites)
	}

	security, err := os.ReadFile(filepath.Join("..", "..", "..", "SECURITY.md"))
	if err != nil {
		t.Fatal(err)
	}
	for _, files := range sites {
		for file := range files {
			if !strings.Contains(string(security), "`pig/extensions/litellm/"+file+"`") {
				t.Errorf("SECURITY.md does not name pig/extensions/litellm/%s", file)
			}
		}
	}
}
