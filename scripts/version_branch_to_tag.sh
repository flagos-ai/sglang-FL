#!/bin/bash

# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euxo pipefail

# This script is used for release.
# It tags all remote branches starting with 'v' with the same name as the branch,
# deletes the corresponding branches from the remote, and pushes the tags to the remote repository.

git fetch origin --prune

# List all branches starting with 'v'
branches=$(git branch -r | grep 'origin/v' | sed 's/origin\///')

# Loop through each branch
for branch in $branches; do
    echo "Processing branch: $branch"

    # Get the commit hash for the branch
    commit_hash=$(git rev-parse origin/$branch)

    # Create a tag with the same name as the branch using the commit hash
    git tag $branch $commit_hash

    # Delete the branch from the remote
    git push origin --delete $branch
done

# Push all tags to the remote repository
git push --tags

echo "All branches starting with 'v' have been tagged, deleted from remote, and pushed to the remote repository."
