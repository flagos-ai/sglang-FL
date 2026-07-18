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

package service

import (
	sglang "github.com/sglang/sglang-go-grpc-sdk"
)

// SGLangService wraps SGLang client
type SGLangService struct {
	client *sglang.Client
}

func NewSGLangService(endpoint, tokenizerPath string) (*SGLangService, error) {
	client, err := sglang.NewClient(sglang.ClientConfig{
		Endpoint:      endpoint,
		TokenizerPath: tokenizerPath,
	})
	if err != nil {
		return nil, err
	}

	return &SGLangService{
		client: client,
	}, nil
}

// Client returns the underlying SGLang client
func (s *SGLangService) Client() *sglang.Client {
	return s.client
}

// Close closes the SGLang client
func (s *SGLangService) Close() error {
	if s.client != nil {
		return s.client.Close()
	}
	return nil
}
