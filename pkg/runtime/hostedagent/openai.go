package hostedagent

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"iter"
	"net/http"
	"os"
	"regexp"
	"strings"
	"time"

	"google.golang.org/adk/model"
	"google.golang.org/genai"
)

const (
	defaultOpenAIBaseURL = "https://api.openai.com/v1"
	openAITimeout        = 30 * time.Second
	openAIVersion        = "v0.0.10"
	buildTag             = "whale-20260622-7"
)

var OpenAIVersion = openAIVersion
var BuildTag = buildTag

func openAIBaseURL() string {
	if u := os.Getenv("OPENAI_BASE_URL"); u != "" {
		return strings.TrimRight(u, "/")
	}
	return defaultOpenAIBaseURL
}

// OpenAIModel adapts the OpenAI chat completions API to the ADK model
// interface.
type OpenAIModel struct {
	name   string
	apiKey string
	client *http.Client
}

type openAIToolDefinition struct {
	Type     string          `json:"type"`
	Function json.RawMessage `json:"function"`
}

type openAIFunction struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
	Arguments   json.RawMessage `json:"arguments,omitempty"`
}

type openAIToolCall struct {
	ID       string         `json:"id"`
	Type     string         `json:"type"`
	Function openAIFunction `json:"function"`
}

type openAIChatRequest struct {
	Model       string                `json:"model"`
	Messages    []openAIMessage       `json:"messages"`
	Temperature float64               `json:"temperature,omitempty"`
	TopP        float64               `json:"top_p,omitempty"`
	MaxTokens   int32                 `json:"max_tokens,omitempty"`
	Stop        []string              `json:"stop,omitempty"`
	Tools       []openAIToolDefinition `json:"tools,omitempty"`
}

type openAIMessage struct {
	Role        string           `json:"role"`
	Content     string           `json:"content,omitempty"`
	ToolCallID  string           `json:"tool_call_id,omitempty"`
	ToolCalls   []openAIToolCall `json:"tool_calls,omitempty"`
}

type openAIChoice struct {
	Message openAIMessage `json:"message"`
}

type openAIChatResponse struct {
	Choices []openAIChoice `json:"choices"`
}

// NewOpenAIModel creates an ADK-compatible model backed by the OpenAI API.
func NewOpenAIModel(apiKey, modelName string) (*OpenAIModel, error) {
	if strings.TrimSpace(apiKey) == "" {
		return nil, fmt.Errorf("api_key is required for openai provider")
	}

	if strings.TrimSpace(modelName) == "" {
		return nil, fmt.Errorf("model is required for openai provider")
	}

	return &OpenAIModel{
		name:   modelName,
		apiKey: apiKey,
		client: &http.Client{Timeout: openAITimeout},
	}, nil
}

// Name returns the configured OpenAI model identifier.
func (m *OpenAIModel) Name() string {
	return m.name
}

// GenerateContent sends a single non-streaming request to the OpenAI API.
func (m *OpenAIModel) GenerateContent(ctx context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		resp, err := m.generate(ctx, req)
		yield(resp, err)
	}
}

func (m *OpenAIModel) generate(ctx context.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
	payload, err := buildChatRequest(req, m.name)
	if err != nil {
		return nil, err
	}

	respBody, err := m.doChatRequest(ctx, payload)
	if err != nil {
		return nil, err
	}

	content, err := parseChatResponse(respBody)
	if err != nil {
		return nil, err
	}

	// Detect tool calls to set TurnComplete correctly.
	// When DeepSeek returns tool_calls, ADK needs another round
	// to execute the tools and feed results back.
	hasToolCalls := false
	for _, part := range content.Parts {
		if part.FunctionCall != nil {
			hasToolCalls = true
			break
		}
	}

	turnComplete := !hasToolCalls

	return &model.LLMResponse{
		Content:      content,
		TurnComplete: turnComplete,
	}, nil
}

func buildChatRequest(req *model.LLMRequest, modelName string) (openAIChatRequest, error) {
	messages := openAIMessagesFromRequest(req)
	if len(messages) == 0 {
		return openAIChatRequest{}, fmt.Errorf("openai request missing content")
	}

	payload := openAIChatRequest{
		Model:    modelName,
		Messages: messages,
	}

	if req != nil && req.Config != nil {
		if req.Config.Temperature != nil {
			payload.Temperature = float64(*req.Config.Temperature)
		}
		if req.Config.TopP != nil {
			payload.TopP = float64(*req.Config.TopP)
		}
		if req.Config.MaxOutputTokens > 0 {
			payload.MaxTokens = req.Config.MaxOutputTokens
		}
		if len(req.Config.StopSequences) > 0 {
			payload.Stop = req.Config.StopSequences
		}

		if tools := openAIToolsFromConfig(req.Config); len(tools) > 0 {
			payload.Tools = tools
		}
	}

	return payload, nil
}

// openAIToolsFromConfig converts genai tool configuration into OpenAI tool definitions.
func openAIToolsFromConfig(cfg *genai.GenerateContentConfig) []openAIToolDefinition {
	if cfg == nil || len(cfg.Tools) == 0 {
		return nil
	}

	var defs []openAIToolDefinition
	for _, t := range cfg.Tools {
		if t == nil {
			continue
		}
		for _, fd := range t.FunctionDeclarations {
			if fd == nil {
				continue
			}
			// OpenAI API requires function names to match ^[a-zA-Z0-9_-]+$
			if !isValidOpenAIFuncName(fd.Name) {
				continue
			}

			params := []byte("{}")
			if fd.Parameters != nil {
				if p, err := json.Marshal(fd.Parameters); err == nil {
					params = p
				}
			} else if fd.ParametersJsonSchema != nil {
				if p, err := json.Marshal(fd.ParametersJsonSchema); err == nil {
					params = p
				}
			}

			fn := openAIFunction{
				Name:        fd.Name,
				Description: fd.Description,
				Parameters:  params,
			}
			fnJSON, err := json.Marshal(fn)
			if err != nil {
				continue
			}
			defs = append(defs, openAIToolDefinition{
				Type:     "function",
				Function: fnJSON,
			})
		}
	}
	return defs
}

// validOpenAIFuncNameRe matches the OpenAI API requirement for function names:
// ^[a-zA-Z0-9_-]+$
var validOpenAIFuncNameRe = regexp.MustCompile(`^[a-zA-Z0-9_-]+$`)

// isValidOpenAIFuncName checks whether a function name is valid per the OpenAI API spec.
func isValidOpenAIFuncName(name string) bool {
	return validOpenAIFuncNameRe.MatchString(name)
}

func (m *OpenAIModel) doChatRequest(ctx context.Context, payload openAIChatRequest) ([]byte, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, fmt.Errorf("marshal openai request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, openAIBaseURL()+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("create openai request: %w", err)
	}

	httpReq.Header.Set("Authorization", "Bearer "+m.apiKey)
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := m.client.Do(httpReq)
	if err != nil {
		return nil, fmt.Errorf("send openai request: %w", err)
	}
	defer func() {
		_ = resp.Body.Close()
	}()

	respBody, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("read openai response: %w", err)
	}

	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		return nil, fmt.Errorf("openai request failed: %s", strings.TrimSpace(string(respBody)))
	}

	return respBody, nil
}

func parseChatResponse(respBody []byte) (*genai.Content, error) {
	var parsed openAIChatResponse
	if err := json.Unmarshal(respBody, &parsed); err != nil {
		return nil, fmt.Errorf("parse openai response: %w", err)
	}

	if len(parsed.Choices) == 0 {
		return nil, fmt.Errorf("openai response missing choices")
	}

	msg := parsed.Choices[0].Message

	// Build content parts from text and tool_calls.
	var parts []*genai.Part

	// Add text content if present.
	if strings.TrimSpace(msg.Content) != "" {
		parts = append(parts, genai.NewPartFromText(msg.Content))
	}

	// Add function call parts for each tool_call.
	for _, tc := range msg.ToolCalls {
		if tc.Type != "function" {
			continue
		}

		// Parse arguments as JSON.
		// DeepSeek returns arguments as a doubly-encoded JSON string:
		// RawMessage is "\"{\\\"path\\\": \\\"...\\\"}\""
		// First try to parse as a string, then as an object.
		var args map[string]any
		if len(tc.Function.Arguments) > 0 {
			var argsStr string
			if err := json.Unmarshal(tc.Function.Arguments, &argsStr); err == nil {
				if err2 := json.Unmarshal([]byte(argsStr), &args); err2 != nil {
					args = map[string]any{"raw": argsStr}
				}
			} else if err2 := json.Unmarshal(tc.Function.Arguments, &args); err2 != nil {
				args = map[string]any{"raw": string(tc.Function.Arguments)}
			}
		}

		parts = append(parts, &genai.Part{
			FunctionCall: &genai.FunctionCall{
				ID:   tc.ID,
				Name: tc.Function.Name,
				Args: args,
			},
		})
	}

	if len(parts) == 0 {
		return nil, fmt.Errorf("openai response missing content and tool_calls")
	}

	return &genai.Content{
		Parts: parts,
		Role:  genai.RoleModel,
	}, nil
}

func openAIMessagesFromRequest(req *model.LLMRequest) []openAIMessage {
	if req == nil {
		return nil
	}

	messages := make([]openAIMessage, 0, len(req.Contents)+1)

	if req.Config != nil && req.Config.SystemInstruction != nil {
		text := contentText(req.Config.SystemInstruction)
		if strings.TrimSpace(text) != "" {
			messages = append(messages, openAIMessage{
				Role:    "system",
				Content: text,
			})
		}
	}

	for _, content := range req.Contents {
		text, toolCalls, toolResponses := contentToOpenAI(content)
		if text == "" && len(toolCalls) == 0 && len(toolResponses) == 0 {
			continue
		}

		role := openAIRole(content.Role)
		if role == "assistant" && len(toolCalls) > 0 {
			messages = append(messages, openAIMessage{
				Role:      "assistant",
				Content:   text,
				ToolCalls: toolCalls,
			})
		} else if len(toolResponses) > 0 {
			for _, tr := range toolResponses {
				messages = append(messages, tr)
			}
		} else if text != "" {
			messages = append(messages, openAIMessage{
				Role:    role,
				Content: text,
			})
		}
	}

	return messages
}

// contentToOpenAI extracts text, tool_calls, and tool responses from a genai.Content.
func contentToOpenAI(content *genai.Content) (string, []openAIToolCall, []openAIMessage) {
	if content == nil {
		return "", nil, nil
	}

	var textParts []string
	var calls []openAIToolCall
	var toolResponses []openAIMessage

	for _, part := range content.Parts {
		if part == nil {
			continue
		}
		if part.Text != "" {
			textParts = append(textParts, part.Text)
		}
		if part.FunctionCall != nil {
			// OpenAI API requires arguments to be a JSON string, not a JSON object.
			argsBytes, err := json.Marshal(part.FunctionCall.Args)
			if err != nil {
				argsBytes = []byte("{}")
			}
			// Marshal the JSON bytes as a JSON string value.
			argsStrBytes, err := json.Marshal(string(argsBytes))
			if err != nil {
				argsStrBytes = []byte(`"{}"`)
			}
			toolCallID := part.FunctionCall.ID
			if toolCallID == "" {
				toolCallID = part.FunctionCall.Name
			}
			calls = append(calls, openAIToolCall{
				ID:   toolCallID,
				Type: "function",
				Function: openAIFunction{
					Name:      part.FunctionCall.Name,
					Arguments: argsStrBytes,
				},
			})
		}
		if part.FunctionResponse != nil {
			// Convert function response to string for DeepSeek compatibility.
			respStr := ""
			if part.FunctionResponse.Response != nil {
				if s, ok := part.FunctionResponse.Response["result"].(string); ok {
					respStr = s
				} else if s, ok := part.FunctionResponse.Response["response"].(string); ok {
					respStr = s
				} else if s, ok := part.FunctionResponse.Response["text"].(string); ok {
					respStr = s
				} else if s, ok := part.FunctionResponse.Response["error"].(string); ok {
					respStr = fmt.Sprintf("error: %s", s)
				} else if s, ok := part.FunctionResponse.Response["content"].(string); ok {
					respStr = s
				} else if s, ok := part.FunctionResponse.Response["output"].(string); ok {
					respStr = s
				} else {
					b, err := json.Marshal(part.FunctionResponse.Response)
					if err == nil {
						respStr = string(b)
					}
				}
			}
			toolCallID := part.FunctionResponse.ID
			if toolCallID == "" {
				toolCallID = part.FunctionResponse.Name
			}
			toolResponses = append(toolResponses, openAIMessage{
				Role:       "tool",
				ToolCallID: toolCallID,
				Content:    respStr,
			})
		}
	}

	return strings.Join(textParts, ""), calls, toolResponses
}

func contentText(content *genai.Content) string {
	if content == nil {
		return ""
	}

	var sb strings.Builder

	for _, part := range content.Parts {
		if part == nil || part.Text == "" {
			continue
		}

		sb.WriteString(part.Text)
	}

	return sb.String()
}

func openAIRole(role string) string {
	switch strings.ToLower(strings.TrimSpace(role)) {
	case "assistant", "model":
		return "assistant"
	case "system":
		return "system"
	default:
		return "user"
	}
}
