#!/usr/bin/env bash
set -e

SRC_DIRS=$(find . -type d \( -name thirdparty -o -name build \) -prune -o -type d -name src -print)

echo "=== 所有 .c 文件 ==="
for d in $SRC_DIRS; do
  find "$d" -type d \( -name thirdparty -o -name build \) -prune -o -type f -name "*.c" -print
done

echo
echo "=== 所有 .cxx 文件 ==="
for d in $SRC_DIRS; do
  find "$d" -type d \( -name thirdparty -o -name build \) -prune -o -type f -name "*.cxx" -print
done

echo
echo "=== src 下可能为第三方/生成代码的目录关键字 ==="
for d in $SRC_DIRS; do
  find "$d" -type d \( -iname "*fastcdr*" -o -iname "*fastdds*" -o -iname "*fastrtps*" \
       -o -iname "*generated*" -o -iname "*nlohmann*" -o -iname "*pegtl*" \
       -o -iname "*asio*" -o -iname "*tinyxml*" -o -iname "*foonathan*" \
       -o -iname "*boost*" -o -iname "*openssl*" -o -iname "*sqlite*" \) -print
done

echo
echo "=== evbs/src/cpp 一级目录 ==="
ls evbs/src/cpp/

echo
echo "=== 大文件 Top 30（按行数） ==="
LIST=$(mktemp)
for d in $SRC_DIRS; do
  find "$d" -type d \( -name thirdparty -o -name build \) -prune -o -type f \
    \( -name "*.c" -o -name "*.cc" -o -name "*.cpp" -o -name "*.cxx" \
       -o -name "*.h" -o -name "*.hpp" -o -name "*.hxx" -o -name "*.inl" \) -print
done > "$LIST"
xargs wc -l < "$LIST" 2>/dev/null | sort -rn | head -30

rm -f "$LIST"
