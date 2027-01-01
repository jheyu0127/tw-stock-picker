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

for attempt in 1 2 3 4 5; do
  if git pull --rebase --autostash && git push; then
    echo "推送成功（第 ${attempt} 次）。"
    exit 0
  fi
  echo "推送失敗，${attempt}/5 次，$((attempt * 5)) 秒後重試..."
  git rebase --abort 2>/dev/null || true
  sleep $((attempt * 5))
done

echo "::error::連續 5 次推送失敗，請檢查 Repo 狀態。"
exit 1
