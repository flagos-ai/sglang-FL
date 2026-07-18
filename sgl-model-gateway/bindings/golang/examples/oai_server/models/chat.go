// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package models

// ChatRequest represents an OpenAI-compatible chat completion request
type ChatRequest struct {
	Model                string                   `json:"model" binding:"required"`
	Messages             []map[string]string      `json:"messages" binding:"required"`
	Stream               bool                     `json:"stream,omitempty"`
	Temperature          *float64                 `json:"temperature,omitempty"`
	TopP                 *float64                 `json:"top_p,omitempty"`
	MaxTokens            *int                     `json:"max_tokens,omitempty"`              // OpenAI API standard field
	MaxCompletionTokens *int                     `json:"max_completion_tokens,omitempty"`    // SGLang-specific field (used by bench_serving.py)
	Tools                []map[string]interface{} `json:"tools,omitempty"`
	ToolChoice           interface{}              `json:"tool_choice,omitempty"`
}
