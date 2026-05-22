#!/usr/bin/env bash
# 统计各 src 目录下文件版权归属
SRC_DIRS=$(find . -type d \( -name thirdparty -o -name build \) -prune -o -type d -name src -print)

for d in $SRC_DIRS; do
  echo "##### $d #####"
  total=0; eprosima=0; liauto=0; other=0
  while IFS= read -r f; do
    total=$((total+1))
    head8=$(head -8 "$f" 2>/dev/null)
    if echo "$head8" | grep -qi "eProsima"; then
      eprosima=$((eprosima+1))
    elif echo "$head8" | grep -qi "Li Auto"; then
      liauto=$((liauto+1))
    else
      other=$((other+1))
    fi
  done < <(find "$d" -type d \( -name thirdparty -o -name build \) -prune -o -type f \
    \( -name "*.cc" -o -name "*.cpp" -o -name "*.cxx" -o -name "*.h" -o -name "*.hpp" -o -name "*.hxx" -o -name "*.inl" \) -print)
  echo "  总文件=$total  eProsima=$eprosima  LiAuto=$liauto  其它/未识别=$other"
done

echo
echo "===== 未识别版权样本（前 10 个） ====="
for d in $SRC_DIRS; do
  find "$d" -type d \( -name thirdparty -o -name build \) -prune -o -type f \
    \( -name "*.cc" -o -name "*.cpp" -o -name "*.cxx" -o -name "*.h" -o -name "*.hpp" -o -name "*.hxx" -o -name "*.inl" \) -print
done | while read -r f; do
  head8=$(head -8 "$f" 2>/dev/null)
  if ! echo "$head8" | grep -qiE "eProsima|Li Auto"; then
    echo "--- $f ---"
    head -5 "$f"
  fi
done | head -80
