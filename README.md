# gonostic

A Go library for an LLM agent loop with tool use, structured output and tiered provider fallback.

## Installation

```bash
go get github.com/tanookiai/gonostic
```

## Core Concepts

### Agent Interface

All agents implement this interface:

```go
type Agent interface {
    Name() string
    Execute(ctx context.Context, task *Task) (*Result, error)
}
```

### Task & Result

```go
// Task is the input to an agent
task := &agent.Task{
    ID:     "task-123",
    Input:  "Summarize this document",
    Files:  []agent.FileInput{imageFile}, // Optional multimodal inputs
    Params: map[string]interface{}{"format": "bullet"},
    Config: &agent.ExecutionConfig{
        MaxIterations:  5,
        TimeoutSeconds: 60,
        Temperature:    0.7, // Passed to model provider
    },
}

// Result contains output, execution audit trail, and metrics
result, err := myAgent.Execute(ctx, task)
fmt.Println(result.Output)
fmt.Println(result.Success)

// Metrics tracking
fmt.Printf("Tokens: %d, LLM Latency: %v\n",
    result.TotalTokenUsage.TotalTokens, result.TotalLLMLatency)

for _, step := range result.Steps {
    fmt.Printf("%s: %s (%v)\n", step.AgentName, step.Action, step.Duration)
}
```

### Tools

Agents can invoke tools during execution:

```go
type Tool interface {
    Name() string
    Description() string
    Schema() interface{} // JSON schema for parameters
    Execute(ctx context.Context, args map[string]interface{}) (ToolResult, error)
}

// ToolResult is what a Tool returns.
type ToolResult struct {
    // Text is what the model reads. When empty, the model reads "<name> result: " followed by Data.
    Text string
    // Parts are extra content, such as images, sent to the model with the tool
    // results on the next user message. Parts are never serialised.
    Parts []Part `json:"-"`
    // Data is the structured payload for the caller.
    Data interface{}
}
```

**Tool results with images:**
Return images in `Parts`. The model sees them on the next turn, through providers that read `Message.Parts`.

```go
func (t *snapshotTool) Execute(ctx context.Context, args map[string]interface{}) (agent.ToolResult, error) {
    png, err := captureFrame(args["time"]) // your code returns PNG bytes
    if err != nil {
        return agent.ToolResult{}, err
    }
    return agent.ToolResult{
        Text:  "frame at 2.0 s",
        Parts: []agent.Part{{Type: "image/png", Data: png}},
    }, nil
}
```

## Agent Types

### LLMAgent

A reasoning agent powered by an LLM with tool use:

```go
agent := agent.NewLLMAgent(agent.LLMAgentConfig{
    Name:   "assistant",
    Prompt: "You are a helpful assistant.", // sent as is
    Model:  myModelProvider, // implements ModelProvider interface
    Tools:  []agent.Tool{searchTool, calcTool},
    MaxTurns: 10,
})

result, err := agent.Execute(ctx, task)
```

**Structured Output:**
Enforce JSON schema on LLM responses:

```go
agent := agent.NewLLMAgent(agent.LLMAgentConfig{
    Name:   "extractor",
    Prompt: "Extract user information from text",
    OutputSchema: map[string]interface{}{
        "type": "object",
        "properties": map[string]interface{}{
            "name": map[string]interface{}{"type": "string"},
            "age":  map[string]interface{}{"type": "integer"},
        },
        "required": []string{"name", "age"},
    },
    Model: myModelProvider,
})
```

**Features:**
- Automatic tool execution
- Multimodal input support (images, PDFs, etc.)
- Structured output via JSON schema

## TieredProvider

Wraps multiple providers with automatic per-provider retry (exponential backoff) and tiered fallback. Tier 0 is tried first; the next tier is only reached after every provider in the current one is exhausted.

```go
tiered := agent.NewTieredProvider(
    [][]agent.ModelProvider{
        {primary, backup}, // tier 0
        {fallback},        // tier 1
    },
    agent.DefaultRetryConfig(), // 2 retries, 500ms initial, 2× backoff, 10s cap
)

// Drop-in replacement for any ModelProvider
myAgent := agent.NewLLMAgent(agent.LLMAgentConfig{Model: tiered, ...})
```

**Non-retryable errors** — implement `RetryableError` on your error type to signal permanent failures (e.g. auth errors, content policy). The framework stops immediately without retrying or falling back.

```go
func (e *MyError) Retryable() bool { return e.StatusCode == 429 || e.StatusCode >= 500 }
```

Set `RetryConfig.SkipTiersOnNonRetryable = true` to fall through to the next tier even on permanent errors.

**Attempt log** — `tiered.Attempts()` returns every provider call made (tier, provider index, retry number, duration, error).

## Implementing ModelProvider

To use `LLMAgent`, implement the `ModelProvider` interface:

```go
type ModelProvider interface {
    Complete(ctx context.Context, req *CompletionRequest) (*ModelResponse, error)
}

type CompletionRequest struct {
    Prompt       string                 // User input prompt
    Files        []FileInput            // Multimodal inputs (images, PDFs)
    Tools        []Tool                 // Available function calling tools
    History      []Message              // Conversation history
    OutputSchema map[string]interface{} // JSON schema for structured output
    Temperature  *float32               // Sampling temperature (nil = use default)
    MaxTokens    *int                   // Max completion tokens (nil = use default)
}

type ModelResponse struct {
    Content   string
    ToolCalls []ToolCall
    Reasoning string
    Finished  bool
    Usage     *TokenUsage // Token usage metadata
}
```

**Example implementation:**
```go
func (p *MyProvider) Complete(ctx context.Context, req *CompletionRequest) (*ModelResponse, error) {
    // Use req.OutputSchema for structured output if provided
    if len(req.OutputSchema) > 0 {
        // Configure your LLM for structured output
    }
    // Use req.Temperature if provided
    if req.Temperature != nil {
        // Apply temperature setting
    }
    // Process req.Files for multimodal input
    // ... implementation
}
```

## Migrating from v0.2.x

Three edits:

1. Change the return type of every `Tool.Execute` from `(interface{}, error)` to `(ToolResult, error)`. Wrap the old value in `ToolResult{Data: value}` or `ToolResult{Text: text}`.
2. `ToolCall.Result` is now a `ToolResult`. Read the old value from `tc.Result.Data`.
3. Set `Part.Data` to `[]byte` for images.

## Removed in v0.5.0

These were not used and are removed:

- `SequentialAgent`, `ParallelAgent`, `PipelineAgent` and their constructors.
- `Executor`, `NewExecutor`, `Job` and the job statuses.
- `SessionAgent` and the other types in `session.go`.
- `MapState`, `NewMapState`, `NewMapStateFrom`, `TaskState` and `Task.State`.
- `LLMAgentConfig.SubAgents`, `Agent.SubAgents()` and the "delegate to" sub-agent path.
- Prompt placeholders: the system prompt is sent as written, so `{name}` is no longer replaced.
- Artifact extraction: `Result.Artifacts` stays, but `LLMAgent` leaves it empty.

## License

MIT
