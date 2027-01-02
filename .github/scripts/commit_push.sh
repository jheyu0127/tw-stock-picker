#!/usr/bin/env bash
# 共用：將指定檔案 commit 並推送回 Repo（含 rebase 重試，避免多個排程同時推送互相衝突）
# 用法：bash .github/scripts/commit_push.sh "commit 訊息" 檔案或資料夾...
set -euo pipefail

msg="$1"
shift

git config --local user.email "github-actions[bot]@users.noreply.github.com"
git config --local user.name "github-actions[bot]"

# 只加入實際存在的路徑，避免 pathspec 錯誤
paths=()
for p in "$@"; do
  if [ -e "$p" ]; then
    paths+=("$p")
  fi
done
if [ "${#paths[@]}" -eq 0 ]; then
  echo "沒有可提交的檔案，略過。"
  exit 0
fi

git add -- "${paths[@]}"
if git diff --staged --quiet; then
  echo "內容無變動，略過重複提交。"
  exit 0
fi

git commit -m "$msg"

generated_files=(
  "docs/synced_data.json"
  "docs/synced_data.js"
  "docs/tw-stock-picker-mobile.html"
)

resolve_generated_conflicts() {
  local conflicted
  conflicted="$(git diff --name-only --diff-filter=U || true)"
  if [ -z "$conflicted" ]; then
    return 1
  fi
  local f
  while IFS= read -r f; do
    [ -z "$f" ] && continue
    local is_gen=0
    local g
    for g in "${generated_files[@]}"; do
      if [ "$f" = "$g" ]; then
        is_gen=1
        break
      fi
    done
    if [ "$is_gen" -eq 0 ]; then
      echo "偵測到非自動生成檔案衝突：${f}"
      return 1
    fi
  done <<< "$conflicted"

  if [ -f "build_webapp_data.py" ] && command -v python >/dev/null 2>&1; then
    echo "自動重建 Web App 生成檔案以解決衝突..."
    python build_webapp_data.py
  else
    git checkout --theirs -- "${generated_files[@]}"
  fi
  git add -- "${generated_files[@]}"
  GIT_EDITOR=true git rebase --continue
}

for attempt in 1 2 3 4 5; do
  if git pull --rebase --autostash; then
    if git push; then
      echo "推送成功（第 ${attempt} 次）。"
      exit 0
    fi
  else
    if resolve_generated_conflicts && git push; then
      echo "衝突已自動重建解決並推送成功（第 ${attempt} 次）。"
      exit 0
    fi
  fi
  echo "推送失敗，${attempt}/5 次，$((attempt * 5)) 秒後重試..."
  git rebase --abort 2>/dev/null || true
  sleep $((attempt * 5))
done

echo "::error::連續 5 次推送失敗，請檢查 Repo 狀態。"
exit 1
