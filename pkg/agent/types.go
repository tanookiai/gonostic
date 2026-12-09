// Package agent provides types and implementations for building AI agent
// systems with tool use, orchestration, and async execution.
package agent

import (
	"context"
	"time"
)

// Agent executes tasks with tools and reasoning.
type Agent interface {
	Name() string
	Execute(ctx context.Context, task *Task) (*Result, error)
	SubAgents() []Agent
}

// FileInput represents a file to be passed as input to the LLM.
type FileInput struct {
	Name     string      // Filename or identifier
	Type     string      // MIME type (e.g., "image/png", "application/pdf", "text/plain")
	Content  []byte      // Raw file content
	URI      string      // Optional URI if file is referenced by path
	Metadata interface{} // Additional metadata about the file
}

// Task represents a unit of work (API-triggered).
type Task struct {
	ID          string
	Input       string                 // User's minimal prompt
	Files       []FileInput            // Files to pass as input to LLM (images, PDFs, etc.)
	Params      map[string]interface{} // Additional parameters
	State       TaskState              // Working state
	Config      *ExecutionConfig
	StartedAt   time.Time
	CompletedAt time.Time

	// Messages, when set, are the conversation after the system prompt, used
	// instead of Input and Files. Used to resume a stopped run, wake a paused
	// run, or continue a chat. Input and Files must be empty when Messages is set.
	Messages []Message

	// StartTurn is the number of model turns this run already used before this
	// Execute call. The turn loop starts at StartTurn, so MaxTurns counts the
	// whole run, not each Execute call. Default 0.
	StartTurn int
}

// Result is the final output of an agent execution.
type Result struct {
	TaskID    string
	Success   bool
	Output    interface{}            // Final result (can be struct, string, map)
	Artifacts []Artifact             // Generated files, images, etc.
	Metadata  map[string]interface{} // Processing metadata
	Error     string
	Truncated bool            // true when max turns reached; tools were stripped on the final turn
	Steps     []ExecutionStep // Audit trail

	// Suspended is true when the loop stopped to wait for async tool results.
	// PendingCalls are the async calls of the last turn, in the order the model
	// asked for them. The caller runs them and resumes with Task.Messages.
	Suspended    bool
	PendingCalls []ToolCall

	// Aggregated metrics
	TotalLLMLatency   time.Duration // Total time spent on LLM calls across all steps
	TotalToolsLatency time.Duration // Total time spent on tool execution across all steps
	TotalTokenUsage   TokenUsage    // Total token usage across all steps
}

// ExecutionStep tracks what happened during a single turn.
type ExecutionStep struct {
	AgentName    string
	Action       string
	Input        interface{}
	Output       interface{}
	Error        string
	Duration     time.Duration // Total step duration (LLM + tools)
	LLMLatency   time.Duration // Time spent on LLM call
	ToolsLatency time.Duration // Time spent on tool execution (sum of all tools)
	Timestamp    time.Time
	TokenUsage   *TokenUsage // Token usage for LLM call in this step
	ToolCalls    []ToolCall
	StateDelta   map[string]interface{}
	StopReason   string // Provider-specific stop/finish reason propagated from ModelResponse
}

// ExecutionConfig controls how a task is executed.
type ExecutionConfig struct {
	MaxIterations  int
	TimeoutSeconds int
	Temperature    float32
	EnablePlan     bool
	CallbackURL    string // For async notifications
}

// Artifact represents generated content (files, images, etc.).
type Artifact struct {
	Type     string // "text", "image", "video", "code", etc.
	MimeType string
	Content  interface{} // Content or reference
	Metadata map[string]interface{}
}

// ToolCall represents a function call made by an agent.
type ToolCall struct {
	ID        string
	Name      string
	Arguments map[string]interface{}
	Result    ToolResult
	Error     error
	Duration  time.Duration
}

// ToolResult is what a Tool returns.
type ToolResult struct {
	// Text is what the model reads. When empty, the model reads "<name> result: " followed by Data.
	Text string
	// Parts are extra content, such as images, sent to the model with the tool
	// results on the next user message. Parts are never serialised.
	Parts []Part `json:"-"`
	// Data is the structured payload for the caller and for Task.State.
	Data interface{}
}

// Tool is a function that agents can invoke.
type Tool interface {
	Name() string
	Description() string
	Schema() interface{} // JSON schema for parameters
	Execute(ctx context.Context, args map[string]interface{}) (ToolResult, error)
}

// AsyncTool is implemented by tools whose result arrives later, from outside
// the loop (for example a job on another worker). The loop never executes
// them: it reports them as pending and suspends.
type AsyncTool interface {
	IsAsync() bool
}

// MessageEvent Kind and Status values, and Message Role values.
const (
	EventMessage     = "message"
	EventToolStarted = "tool_started"
	EventToolResult  = "tool_result"

	StatusOK     = "ok"
	StatusFailed = "failed"

	RoleSystem    = "system"
	RoleUser      = "user"
	RoleAssistant = "assistant"
)

// MessageEvent is one message produced by the agent loop.
type MessageEvent struct {
	Kind     string        // EventMessage, EventToolStarted or EventToolResult
	Role     string        // RoleAssistant for Kind EventMessage; "" otherwise
	Status   string        // StatusOK or StatusFailed
	Text     string        // exact text the loop put in the history for this message
	ToolCall *ToolCall     // set for EventToolStarted and EventToolResult; nil otherwise
	Usage    *TokenUsage   // set for Kind EventMessage with Status StatusOK
	Latency  time.Duration // model latency for Kind EventMessage; tool duration for EventToolResult
	Err      error         // provider error for a failed EventMessage; tool error for EventToolResult
}

// CompletionRequest encapsulates all parameters for LLM completion.
// This provides a clean, extensible way to pass parameters to model providers.
type CompletionRequest struct {
	Prompt       string                 // User input prompt
	Files        []FileInput            // Optional multimodal inputs (images, PDFs, etc.)
	Tools        []Tool                 // Optional function calling tools
	History      []Message              // Conversation history
	OutputSchema map[string]interface{} // Optional JSON schema for structured output (nil = unstructured)
	Temperature  *float32               // Optional sampling temperature (nil = use provider default)
	MaxTokens    *int                   // Optional max completion tokens (nil = use provider default)
}

// ModelProvider interfaces with LLM backends.
type ModelProvider interface {
	Complete(ctx context.Context, req *CompletionRequest) (*ModelResponse, error)
}

// RetryableError is implemented by provider errors that can signal
// whether the framework should retry the call.
// If an error does not implement this interface, the framework treats it as
// retryable by default (safe assumption: unknown errors may be transient).
type RetryableError interface {
	error
	Retryable() bool
}

// TokenUsage tracks token consumption for LLM calls (model-agnostic).
type TokenUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

// ModelResponse is the response from an LLM.
type ModelResponse struct {
	Content    string
	ToolCalls  []ToolCall
	Reasoning  string
	Finished   bool
	Usage      *TokenUsage // Token usage metadata (provider-dependent)
	StopReason string      // Provider-specific stop/finish reason (e.g. "end_turn", "max_tokens", "STOP")
}

// Message represents a conversation message.
type Message struct {
	Role    string
	Content string
	Parts   []Part
}

// Part represents a segment of a multimodal message.
type Part struct {
	Type string
	Text string
	Data interface{}
}
