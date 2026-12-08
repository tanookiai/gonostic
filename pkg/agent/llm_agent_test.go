package agent

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
)

// truncTestProvider returns tool calls when tools are present, text when stripped.
type truncTestProvider struct {
	calls atomic.Int32
}

func (p *truncTestProvider) Complete(_ context.Context, req *CompletionRequest) (*ModelResponse, error) {
	p.calls.Add(1)
	if len(req.Tools) > 0 {
		return &ModelResponse{
			Content: "I'll call the tool",
			ToolCalls: []ToolCall{
				{ID: "1", Name: "stub_tool", Arguments: map[string]interface{}{}},
			},
		}, nil
	}
	return &ModelResponse{Content: "final summary", Finished: true}, nil
}

// textOnlyProvider always returns text with no tool calls.
type textOnlyProvider struct{}

func (p *textOnlyProvider) Complete(_ context.Context, _ *CompletionRequest) (*ModelResponse, error) {
	return &ModelResponse{Content: "done", Finished: true}, nil
}

// stubTool is a tool that returns fixed data and counts its calls.
type stubTool struct{ calls atomic.Int32 }

func (t *stubTool) Name() string        { return "stub_tool" }
func (t *stubTool) Description() string { return "stub" }
func (t *stubTool) Schema() interface{} { return nil }
func (t *stubTool) Execute(_ context.Context, _ map[string]interface{}) (ToolResult, error) {
	t.calls.Add(1)
	return ToolResult{Data: "stub result"}, nil
}

// namedTool returns a fixed ToolResult under a given name and counts its calls.
type namedTool struct {
	name  string
	res   ToolResult
	calls atomic.Int32
}

func (t *namedTool) Name() string        { return t.name }
func (t *namedTool) Description() string { return "named" }
func (t *namedTool) Schema() interface{} { return nil }
func (t *namedTool) Execute(_ context.Context, _ map[string]interface{}) (ToolResult, error) {
	t.calls.Add(1)
	return t.res, nil
}

// failingTool returns a result together with err and counts its calls.
type failingTool struct {
	name  string
	res   ToolResult
	err   error
	calls atomic.Int32
}

func (t *failingTool) Name() string        { return t.name }
func (t *failingTool) Description() string { return "failing" }
func (t *failingTool) Schema() interface{} { return nil }
func (t *failingTool) Execute(_ context.Context, _ map[string]interface{}) (ToolResult, error) {
	t.calls.Add(1)
	return t.res, t.err
}

// toolThenTextProvider returns the given tool calls once, then text, and counts its calls.
type toolThenTextProvider struct {
	calls atomic.Int32
	tools []ToolCall
}

func (p *toolThenTextProvider) Complete(_ context.Context, _ *CompletionRequest) (*ModelResponse, error) {
	if p.calls.Add(1) == 1 {
		return &ModelResponse{ToolCalls: p.tools}, nil
	}
	return &ModelResponse{Content: "done", Finished: true}, nil
}

// recordingProvider returns the given tool calls once, then text. It stores a
// copy of the History slice of every request and counts its calls.
type recordingProvider struct {
	calls   atomic.Int32
	tools   []ToolCall
	history [][]Message
}

func (p *recordingProvider) Complete(_ context.Context, req *CompletionRequest) (*ModelResponse, error) {
	p.history = append(p.history, append([]Message(nil), req.History...))
	if p.calls.Add(1) == 1 {
		return &ModelResponse{ToolCalls: p.tools}, nil
	}
	return &ModelResponse{Content: "done", Finished: true}, nil
}

// errBoom is the error returned by failingTool in tests.
var errBoom = errors.New("boom")

func TestLLMAgentMaxTurnsTruncation(t *testing.T) {
	provider := &truncTestProvider{}

	ag := NewLLMAgent(LLMAgentConfig{
		Name:     "trunc-agent",
		Prompt:   "test",
		Model:    provider,
		Tools:    []Tool{&stubTool{}},
		MaxTurns: MaxTurnsConfig{Limit: 3, Graceful: true},
	})

	task := &Task{ID: "t1", Input: "go"}

	result, err := ag.Execute(context.Background(), task)

	if err != nil {
		t.Fatalf("expected nil error, got: %v", err)
	}
	if !result.Success {
		t.Error("expected Success=true")
	}
	if !result.Truncated {
		t.Error("expected Truncated=true")
	}
	if result.Output != "final summary" {
		t.Errorf("expected output 'final summary', got: %v", result.Output)
	}
	if len(result.Steps) != 3 {
		t.Errorf("expected 3 steps, got %d", len(result.Steps))
	}
	if int(provider.calls.Load()) != 3 {
		t.Errorf("expected 3 provider calls, got %d", provider.calls.Load())
	}
}

func TestLLMAgentMaxTurnsError(t *testing.T) {
	provider := &truncTestProvider{}

	ag := NewLLMAgent(LLMAgentConfig{
		Name:     "error-agent",
		Prompt:   "test",
		Model:    provider,
		Tools:    []Tool{&stubTool{}},
		MaxTurns: MaxTurnsConfig{Limit: 3}, // Graceful omitted — original error behavior expected
	})

	task := &Task{ID: "t3", Input: "go"}

	result, err := ag.Execute(context.Background(), task)

	if err == nil {
		t.Fatal("expected an error when GracefulMaxTurns is false")
	}
	if result.Success {
		t.Error("expected Success=false")
	}
	if result.Truncated {
		t.Error("expected Truncated=false")
	}
}

func TestLLMAgentNormalCompletion(t *testing.T) {
	ag := NewLLMAgent(LLMAgentConfig{
		Name:     "normal-agent",
		Prompt:   "test",
		Model:    &textOnlyProvider{},
		MaxTurns: MaxTurnsConfig{Limit: 5},
	})

	task := &Task{ID: "t2", Input: "go"}

	result, err := ag.Execute(context.Background(), task)

	if err != nil {
		t.Fatalf("expected nil error, got: %v", err)
	}
	if !result.Success {
		t.Error("expected Success=true")
	}
	if result.Truncated {
		t.Error("expected Truncated=false for normal completion")
	}
	if len(result.Steps) != 1 {
		t.Errorf("expected 1 step, got %d", len(result.Steps))
	}
}

// spec describes one fake tool; a non-nil err makes it a failingTool.
type spec struct {
	name string
	res  ToolResult
	err  error
}

func TestAgent_FormatToolResults(t *testing.T) {
	tests := []struct {
		name  string
		calls []ToolCall
		want  string
	}{
		{"Success_text_wins_over_data", []ToolCall{{Name: "t", Result: ToolResult{Text: "hello", Data: "ignored"}}}, "hello"},
		{"Success_data_fallback", []ToolCall{{Name: "t", Result: ToolResult{Data: "payload"}}}, "t result: payload"},
		{"Success_nil_data", []ToolCall{{Name: "t", Result: ToolResult{}}}, "t result: "},
		{"Failed_tool_error", []ToolCall{{Name: "t", Error: errBoom}}, "t failed: boom"},
		{"Failed_error_with_result_present", []ToolCall{{Name: "t", Result: ToolResult{Text: "hello", Data: "payload"}, Error: errBoom}}, "t failed: boom"},
		{"Success_two_calls_joined_by_newline", []ToolCall{
			{Name: "a", Result: ToolResult{Text: "first"}},
			{Name: "b", Result: ToolResult{Data: 7}},
		}, "first\nb result: 7"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := FormatToolResults(tt.calls); got != tt.want {
				t.Errorf("got %q, want %q", got, tt.want)
			}
		})
	}
}

func TestLLMAgent_Execute_state(t *testing.T) {
	tests := []struct {
		name    string
		state   TaskState
		tools   []spec
		calls   []ToolCall
		want    map[string]interface{}
		wantErr error
	}{
		{
			name:  "Success_map_data_merges_keys",
			state: TaskState{data: map[string]interface{}{"seed": 1}},
			tools: []spec{{name: "map_tool", res: ToolResult{Data: map[string]interface{}{"k": "v"}}}},
			calls: []ToolCall{{ID: "1", Name: "map_tool", Arguments: map[string]interface{}{}}},
			want:  map[string]interface{}{"seed": 1, "k": "v"},
		},
		{
			name:  "Success_non_map_data_stored_under_tool_result_key",
			tools: []spec{{name: "str_tool", res: ToolResult{Data: "x"}}},
			calls: []ToolCall{{ID: "1", Name: "str_tool", Arguments: map[string]interface{}{}}},
			want:  map[string]interface{}{"str_tool_result": "x"},
		},
		{
			name:  "Success_nil_data_with_text_leaves_state_empty",
			tools: []spec{{name: "text_tool", res: ToolResult{Text: "hi"}}},
			calls: []ToolCall{{ID: "1", Name: "text_tool", Arguments: map[string]interface{}{}}},
			want:  map[string]interface{}{},
		},
		{
			name:  "Success_zero_state_task",
			state: TaskState{},
			tools: []spec{
				{name: "map_tool", res: ToolResult{Data: map[string]interface{}{"k": "v"}}},
				{name: "str_tool", res: ToolResult{Data: "x"}},
			},
			calls: []ToolCall{
				{ID: "1", Name: "map_tool", Arguments: map[string]interface{}{}},
				{ID: "2", Name: "str_tool", Arguments: map[string]interface{}{}},
			},
			want: map[string]interface{}{"k": "v", "str_tool_result": "x"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			provider := &toolThenTextProvider{tools: tt.calls}
			var tools []Tool
			named := map[string]*namedTool{}
			for _, s := range tt.tools {
				nt := &namedTool{name: s.name, res: s.res}
				named[s.name] = nt
				tools = append(tools, nt)
			}
			ag := NewLLMAgent(LLMAgentConfig{Name: "state", Prompt: "test", Model: provider, Tools: tools})
			task := &Task{ID: "t1", Input: "go", State: tt.state}

			_, err := ag.Execute(context.Background(), task)

			if !errors.Is(err, tt.wantErr) {
				t.Fatalf("err = %v, want %v", err, tt.wantErr)
			}
			if got := provider.calls.Load(); got != 2 {
				t.Errorf("provider calls = %d, want 2", got)
			}
			for name, nt := range named {
				if got := nt.calls.Load(); got != 1 {
					t.Errorf("tool %s calls = %d, want 1", name, got)
				}
			}
			got := map[string]interface{}{}
			task.State.Range(func(k string, v interface{}) { got[k] = v })
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("state = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestLLMAgent_Execute_toolResultParts(t *testing.T) {
	png1 := Part{Type: "image/png", Data: []byte{1}}
	jpg2 := Part{Type: "image/jpeg", Data: []byte{2}}
	notFound := errors.New("tool not found: ghost")

	tests := []struct {
		name string
		// tools are the fakes registered with the agent; calls may name tools not listed here.
		tools []spec
		calls []ToolCall
		// wantToolCalls is the expected Execute count per registered tool.
		wantToolCalls map[string]int32
		// wantCallErrs is the expected Error per model tool call, by call ID.
		wantCallErrs map[string]error
		want         Message
	}{
		{
			name:          "Success_one_png_part",
			tools:         []spec{{name: "snap", res: ToolResult{Text: "frame ok", Parts: []Part{{Type: "image/png", Data: []byte{1, 2, 3}}}}}},
			calls:         []ToolCall{{ID: "1", Name: "snap", Arguments: map[string]interface{}{}}},
			wantToolCalls: map[string]int32{"snap": 1},
			wantCallErrs:  map[string]error{"1": nil},
			want:          Message{Role: "user", Content: "frame ok", Parts: []Part{{Type: "image/png", Data: []byte{1, 2, 3}}}},
		},
		{
			name: "Success_parts_keep_call_order",
			tools: []spec{
				{name: "a", res: ToolResult{Text: "a ok", Parts: []Part{png1}}},
				{name: "b", res: ToolResult{Text: "b ok", Parts: []Part{jpg2}}},
			},
			calls: []ToolCall{
				{ID: "1", Name: "a", Arguments: map[string]interface{}{}},
				{ID: "2", Name: "b", Arguments: map[string]interface{}{}},
			},
			wantToolCalls: map[string]int32{"a": 1, "b": 1},
			wantCallErrs:  map[string]error{"1": nil, "2": nil},
			want:          Message{Role: "user", Content: "a ok\nb ok", Parts: []Part{png1, jpg2}},
		},
		{
			name:          "Failed_tool_adds_no_parts",
			tools:         []spec{{name: "bad", res: ToolResult{Parts: []Part{png1}}, err: errBoom}},
			calls:         []ToolCall{{ID: "1", Name: "bad", Arguments: map[string]interface{}{}}},
			wantToolCalls: map[string]int32{"bad": 1},
			wantCallErrs:  map[string]error{"1": errBoom},
			want:          Message{Role: "user", Content: "bad failed: boom", Parts: nil},
		},
		{
			name:          "Failed_tool_not_found_adds_no_parts",
			calls:         []ToolCall{{ID: "1", Name: "ghost", Arguments: map[string]interface{}{}}},
			wantToolCalls: map[string]int32{},
			wantCallErrs:  map[string]error{"1": notFound},
			want:          Message{Role: "user", Content: "ghost failed: tool not found: ghost", Parts: nil},
		},
		{
			name: "Success_mixed_turn_failed_call_skipped",
			tools: []spec{
				{name: "a", res: ToolResult{Text: "a ok", Parts: []Part{png1}}},
				{name: "bad", res: ToolResult{Parts: []Part{{Type: "image/gif", Data: []byte{9}}}}, err: errBoom},
				{name: "b", res: ToolResult{Text: "b ok", Parts: []Part{jpg2}}},
			},
			calls: []ToolCall{
				{ID: "1", Name: "a", Arguments: map[string]interface{}{}},
				{ID: "2", Name: "bad", Arguments: map[string]interface{}{}},
				{ID: "3", Name: "ghost", Arguments: map[string]interface{}{}},
				{ID: "4", Name: "b", Arguments: map[string]interface{}{}},
			},
			wantToolCalls: map[string]int32{"a": 1, "bad": 1, "b": 1},
			wantCallErrs:  map[string]error{"1": nil, "2": errBoom, "3": notFound, "4": nil},
			want: Message{
				Role:    "user",
				Content: "a ok\nbad failed: boom\nghost failed: tool not found: ghost\nb ok",
				Parts:   []Part{png1, jpg2},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			provider := &recordingProvider{tools: tt.calls}
			var tools []Tool
			counts := map[string]func() int32{}
			for _, s := range tt.tools {
				if s.err != nil {
					ft := &failingTool{name: s.name, res: s.res, err: s.err}
					tools = append(tools, ft)
					counts[s.name] = ft.calls.Load
				} else {
					nt := &namedTool{name: s.name, res: s.res}
					tools = append(tools, nt)
					counts[s.name] = nt.calls.Load
				}
			}
			ag := NewLLMAgent(LLMAgentConfig{Name: "rec", Prompt: "test", Model: provider, Tools: tools})
			task := &Task{ID: "t1", Input: "go"}

			if _, err := ag.Execute(context.Background(), task); err != nil {
				t.Fatalf("unexpected error: %v", err)
			}

			if got := provider.calls.Load(); got != 2 {
				t.Fatalf("provider calls = %d, want 2", got)
			}
			for name, want := range tt.wantToolCalls {
				if got := counts[name](); got != want {
					t.Errorf("tool %s calls = %d, want %d", name, got, want)
				}
			}
			// The provider shares its ToolCall slice with the agent, so Error is visible here.
			for _, tc := range provider.tools {
				wantErr := tt.wantCallErrs[tc.ID]
				if errors.Is(wantErr, errBoom) || wantErr == nil {
					if !errors.Is(tc.Error, wantErr) {
						t.Errorf("call %s Error = %v, want %v", tc.ID, tc.Error, wantErr)
					}
				} else if tc.Error == nil || tc.Error.Error() != wantErr.Error() {
					t.Errorf("call %s Error = %v, want %v", tc.ID, tc.Error, wantErr)
				}
			}

			first, second := provider.history[0], provider.history[1]
			if len(second) != len(first)+2 {
				t.Fatalf("second request has %d messages, want %d", len(second), len(first)+2)
			}
			if !reflect.DeepEqual(second[:len(first)], first) {
				t.Errorf("earlier messages changed: got %+v, want %+v", second[:len(first)], first)
			}
			if got := second[len(second)-1]; !reflect.DeepEqual(got, tt.want) {
				t.Errorf("last message = %+v, want %+v", got, tt.want)
			}
		})
	}
}

func TestToolResult_Parts_json(t *testing.T) {
	tests := []struct {
		name         string
		call         ToolCall
		wantContains []string
		wantAbsent   []string
		wantErr      error
	}{
		{
			name:         "Success_parts_not_serialised",
			call:         ToolCall{Name: "snap", Result: ToolResult{Text: "ok", Parts: []Part{{Type: "image/png", Data: []byte{1, 2, 3}}}}},
			wantContains: []string{`"Text":"ok"`},
			wantAbsent:   []string{"Parts", "image/png", "AQID"},
		},
		{
			name:         "Success_text_and_data_serialised",
			call:         ToolCall{Name: "snap", Result: ToolResult{Text: "frame ok", Data: "payload-42", Parts: []Part{{Type: "image/png", Data: []byte{1, 2, 3}}}}},
			wantContains: []string{`"Text":"frame ok"`, `"Data":"payload-42"`},
			wantAbsent:   []string{"Parts", "AQID"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, err := json.Marshal(tt.call)

			if !errors.Is(err, tt.wantErr) {
				t.Fatalf("err = %v, want %v", err, tt.wantErr)
			}
			for _, s := range tt.wantContains {
				if !strings.Contains(string(b), s) {
					t.Errorf("json %s does not contain %s", b, s)
				}
			}
			for _, s := range tt.wantAbsent {
				if strings.Contains(string(b), s) {
					t.Errorf("json %s contains %s", b, s)
				}
			}
		})
	}
}

// captureReqProvider records a copy of every CompletionRequest and always
// returns a finished text response.
type captureReqProvider struct {
	reqs []CompletionRequest
}

func (p *captureReqProvider) Complete(_ context.Context, req *CompletionRequest) (*ModelResponse, error) {
	p.reqs = append(p.reqs, *req)
	return &ModelResponse{Content: "done", Finished: true}, nil
}

// noCallProvider fails the test if it is ever called.
type noCallProvider struct{ called bool }

func (p *noCallProvider) Complete(_ context.Context, _ *CompletionRequest) (*ModelResponse, error) {
	p.called = true
	return &ModelResponse{Content: "unexpected"}, nil
}

// errorProvider always returns the given error.
type errorProvider struct{ err error }

func (p *errorProvider) Complete(_ context.Context, _ *CompletionRequest) (*ModelResponse, error) {
	return nil, p.err
}

// alwaysToolsProvider always returns the same single tool call, and counts its calls.
type alwaysToolsProvider struct{ calls atomic.Int32 }

func (p *alwaysToolsProvider) Complete(_ context.Context, _ *CompletionRequest) (*ModelResponse, error) {
	p.calls.Add(1)
	return &ModelResponse{ToolCalls: []ToolCall{{ID: "1", Name: "stub_tool", Arguments: map[string]interface{}{}}}}, nil
}

// twoPhaseTestProvider returns a tool call, then text, then a structured
// result — matching the three model calls of one two-phase run.
type twoPhaseTestProvider struct{ calls atomic.Int32 }

func (p *twoPhaseTestProvider) Complete(_ context.Context, _ *CompletionRequest) (*ModelResponse, error) {
	switch p.calls.Add(1) {
	case 1:
		return &ModelResponse{ToolCalls: []ToolCall{{ID: "1", Name: "stub_tool", Arguments: map[string]interface{}{}}}}, nil
	case 2:
		return &ModelResponse{Content: "thinking done"}, nil
	default:
		return &ModelResponse{Content: `{"result":"ok"}`}, nil
	}
}

// asyncStubTool is an AsyncTool that counts Execute calls, expected to stay at 0.
type asyncStubTool struct {
	name  string
	calls atomic.Int32
}

func (t *asyncStubTool) Name() string        { return t.name }
func (t *asyncStubTool) Description() string { return "async stub" }
func (t *asyncStubTool) Schema() interface{} { return nil }
func (t *asyncStubTool) Execute(_ context.Context, _ map[string]interface{}) (ToolResult, error) {
	t.calls.Add(1)
	return ToolResult{}, nil
}
func (t *asyncStubTool) IsAsync() bool { return true }

// T1: a Messages-based run produces the same first-request History and Prompt
// as the equivalent Input-based run.
func TestLLMAgent_Execute_messagesMatchesInput(t *testing.T) {
	runA := &captureReqProvider{}
	agA := NewLLMAgent(LLMAgentConfig{Name: "a", Prompt: "sys", Model: runA})
	if _, err := agA.Execute(context.Background(), &Task{ID: "a", Input: "hi"}); err != nil {
		t.Fatalf("run A: unexpected error: %v", err)
	}

	runB := &captureReqProvider{}
	agB := NewLLMAgent(LLMAgentConfig{Name: "b", Prompt: "sys", Model: runB})
	taskB := &Task{ID: "b", Messages: []Message{{Role: "user", Content: "hi", Parts: []Part{}}}}
	if _, err := agB.Execute(context.Background(), taskB); err != nil {
		t.Fatalf("run B: unexpected error: %v", err)
	}

	runB2 := &captureReqProvider{}
	agB2 := NewLLMAgent(LLMAgentConfig{Name: "b2", Prompt: "sys", Model: runB2})
	taskB2 := &Task{ID: "b2", Input: "", Messages: []Message{{Role: "user", Content: "hi", Parts: []Part{}}}}
	if _, err := agB2.Execute(context.Background(), taskB2); err != nil {
		t.Fatalf("run B2: unexpected error: %v", err)
	}

	if !reflect.DeepEqual(runA.reqs[0].History, runB.reqs[0].History) {
		t.Errorf("History mismatch: A=%+v B=%+v", runA.reqs[0].History, runB.reqs[0].History)
	}
	if runA.reqs[0].Prompt != runB.reqs[0].Prompt {
		t.Errorf("Prompt mismatch: A=%q B=%q", runA.reqs[0].Prompt, runB.reqs[0].Prompt)
	}
	if !reflect.DeepEqual(runB.reqs[0], runB2.reqs[0]) {
		t.Errorf("B vs B2 (explicit empty Input) mismatch: %+v vs %+v", runB.reqs[0], runB2.reqs[0])
	}
}

// T2: Messages combined with Input, or with Files, is rejected before any model call.
func TestLLMAgent_Execute_messagesCombinedError(t *testing.T) {
	wantErr := "task: Messages cannot be combined with Input or Files"
	tests := []struct {
		name string
		task *Task
	}{
		{"Messages_with_Input", &Task{ID: "t", Input: "hi", Messages: []Message{{Role: "user", Content: "hi"}}}},
		{"Messages_with_Files", &Task{ID: "t", Files: []FileInput{{Name: "f"}}, Messages: []Message{{Role: "user", Content: "hi"}}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			provider := &noCallProvider{}
			ag := NewLLMAgent(LLMAgentConfig{Name: "e", Prompt: "sys", Model: provider})

			result, err := ag.Execute(context.Background(), tt.task)

			if err == nil || err.Error() != wantErr {
				t.Fatalf("err = %v, want %q", err, wantErr)
			}
			if result.Error != wantErr {
				t.Errorf("result.Error = %q, want %q", result.Error, wantErr)
			}
			if provider.called {
				t.Error("model should not have been called")
			}
		})
	}
}

// T3: OnMessage events fire in order for a tool turn followed by a final answer.
func TestLLMAgent_Execute_onMessageEvents(t *testing.T) {
	calls := []ToolCall{{ID: "1", Name: "stub_tool", Arguments: map[string]interface{}{}}}
	provider := &toolThenTextProvider{tools: calls}
	tool := &stubTool{}
	var events []MessageEvent

	ag := NewLLMAgent(LLMAgentConfig{
		Name: "ev", Prompt: "test", Model: provider, Tools: []Tool{tool},
		OnMessage: func(_ context.Context, ev MessageEvent) error {
			events = append(events, ev)
			return nil
		},
	})

	if _, err := ag.Execute(context.Background(), &Task{ID: "t", Input: "go"}); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	wantKinds := []string{"message", "tool_started", "tool_result", "message"}
	if len(events) != len(wantKinds) {
		t.Fatalf("got %d events, want %d: %+v", len(events), len(wantKinds), events)
	}
	for i, k := range wantKinds {
		if events[i].Kind != k {
			t.Errorf("event %d kind = %q, want %q", i, events[i].Kind, k)
		}
	}

	wantToolResultText := FormatToolResults([]ToolCall{{Name: "stub_tool", Result: ToolResult{Data: "stub result"}}})
	if events[2].Text != wantToolResultText {
		t.Errorf("tool_result Text = %q, want %q", events[2].Text, wantToolResultText)
	}
	if events[0].Text != formatToolCalls(calls) {
		t.Errorf("first message Text = %q, want %q", events[0].Text, formatToolCalls(calls))
	}
}

// T4: an OnMessage error on tool_started stops the tool from running and
// propagates through errors.Is.
func TestLLMAgent_Execute_onMessageErrorStopsToolStarted(t *testing.T) {
	hookErr := errors.New("hook stop")
	calls := []ToolCall{{ID: "1", Name: "stub_tool", Arguments: map[string]interface{}{}}}
	provider := &toolThenTextProvider{tools: calls}
	tool := &stubTool{}

	ag := NewLLMAgent(LLMAgentConfig{
		Name: "stop", Prompt: "test", Model: provider, Tools: []Tool{tool},
		OnMessage: func(_ context.Context, ev MessageEvent) error {
			if ev.Kind == "tool_started" {
				return hookErr
			}
			return nil
		},
	})

	_, err := ag.Execute(context.Background(), &Task{ID: "t", Input: "go"})

	if !errors.Is(err, hookErr) {
		t.Fatalf("err = %v, want wrapping %v", err, hookErr)
	}
	if tool.calls.Load() != 0 {
		t.Errorf("tool should not have run, calls = %d", tool.calls.Load())
	}
}

// T5: a provider error produces one failed message event and Execute returns the provider error.
func TestLLMAgent_Execute_onMessageProviderError(t *testing.T) {
	provErr := errors.New("provider boom")
	var events []MessageEvent

	ag := NewLLMAgent(LLMAgentConfig{
		Name: "err", Prompt: "test", Model: &errorProvider{err: provErr},
		OnMessage: func(_ context.Context, ev MessageEvent) error {
			events = append(events, ev)
			return nil
		},
	})

	_, err := ag.Execute(context.Background(), &Task{ID: "t", Input: "go"})

	if !errors.Is(err, provErr) {
		t.Fatalf("err = %v, want %v", err, provErr)
	}
	if len(events) != 1 {
		t.Fatalf("got %d events, want 1: %+v", len(events), events)
	}
	if events[0].Kind != "message" || events[0].Status != "failed" {
		t.Errorf("event = %+v, want Kind=message Status=failed", events[0])
	}
	if !errors.Is(events[0].Err, provErr) {
		t.Errorf("event.Err = %v, want %v", events[0].Err, provErr)
	}
}

// T6: a turn with sync, async and sync calls runs only the sync ones and suspends.
func TestLLMAgent_Execute_asyncToolsSuspend(t *testing.T) {
	callsResp := []ToolCall{
		{ID: "1", Name: "syncA", Arguments: map[string]interface{}{}},
		{ID: "2", Name: "asyncB", Arguments: map[string]interface{}{}},
		{ID: "3", Name: "syncC", Arguments: map[string]interface{}{}},
	}
	provider := &toolThenTextProvider{tools: callsResp}
	syncA := &namedTool{name: "syncA", res: ToolResult{Data: "a"}}
	asyncB := &asyncStubTool{name: "asyncB"}
	syncC := &namedTool{name: "syncC", res: ToolResult{Data: "c"}}
	var kinds []string

	ag := NewLLMAgent(LLMAgentConfig{
		Name: "susp", Prompt: "test", Model: provider,
		Tools: []Tool{syncA, asyncB, syncC},
		OnMessage: func(_ context.Context, ev MessageEvent) error {
			name := ""
			if ev.ToolCall != nil {
				name = ev.ToolCall.Name
			}
			kinds = append(kinds, ev.Kind+"("+name+")")
			return nil
		},
	})

	result, err := ag.Execute(context.Background(), &Task{ID: "t", Input: "go"})

	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !result.Suspended {
		t.Error("expected Suspended=true")
	}
	if result.Success {
		t.Error("expected Success=false")
	}
	if result.Output != nil {
		t.Errorf("expected Output=nil, got %v", result.Output)
	}
	if len(result.PendingCalls) != 1 || result.PendingCalls[0].Name != "asyncB" {
		t.Errorf("PendingCalls = %+v, want only asyncB", result.PendingCalls)
	}
	if syncA.calls.Load() != 1 || syncC.calls.Load() != 1 {
		t.Errorf("sync tool calls = %d,%d, want 1,1", syncA.calls.Load(), syncC.calls.Load())
	}
	if asyncB.calls.Load() != 0 {
		t.Errorf("async tool should not run, calls = %d", asyncB.calls.Load())
	}
	if provider.calls.Load() != 1 {
		t.Errorf("provider calls = %d, want 1", provider.calls.Load())
	}

	wantKinds := []string{"message()", "tool_started(syncA)", "tool_result(syncA)", "tool_started(asyncB)", "tool_started(syncC)", "tool_result(syncC)"}
	if !reflect.DeepEqual(kinds, wantKinds) {
		t.Errorf("events = %v, want %v", kinds, wantKinds)
	}
}

// T7: StartTurn resumes the turn counter so MaxTurns counts the whole run.
func TestLLMAgent_Execute_startTurn(t *testing.T) {
	provider := &alwaysToolsProvider{}
	ag := NewLLMAgent(LLMAgentConfig{
		Name: "st", Prompt: "test", Model: provider, Tools: []Tool{&stubTool{}},
		MaxTurns: MaxTurnsConfig{Limit: 3},
	})

	_, err := ag.Execute(context.Background(), &Task{ID: "t", Input: "go", StartTurn: 2})

	if err == nil {
		t.Fatal("expected max-turns error")
	}
	if provider.calls.Load() != 1 {
		t.Errorf("provider calls = %d, want 1", provider.calls.Load())
	}
}

// T8: the two-phase final turn sends its own message(ok) event.
func TestLLMAgent_Execute_twoPhaseFinalTurnEvent(t *testing.T) {
	provider := &twoPhaseTestProvider{}
	var events []MessageEvent

	ag := NewLLMAgent(LLMAgentConfig{
		Name: "tp", Prompt: "test", Model: provider,
		Tools:        []Tool{&stubTool{}},
		OutputSchema: map[string]interface{}{"type": "object"},
		TwoPhase:     true,
		OnMessage: func(_ context.Context, ev MessageEvent) error {
			events = append(events, ev)
			return nil
		},
	})

	result, err := ag.Execute(context.Background(), &Task{ID: "t", Input: "go"})

	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !result.Success {
		t.Error("expected Success=true")
	}

	var msgEvents []MessageEvent
	for _, ev := range events {
		if ev.Kind == "message" {
			msgEvents = append(msgEvents, ev)
		}
	}
	if len(msgEvents) != 3 {
		t.Fatalf("got %d message events, want 3: %+v", len(msgEvents), msgEvents)
	}
	if last := msgEvents[len(msgEvents)-1].Text; last != `{"result":"ok"}` {
		t.Errorf("final message event Text = %q, want structured output content", last)
	}
}
