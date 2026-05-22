#!/usr/bin/env bash
for f in \
  evbs/src/cpp/rtps/RTPSDomain.cpp \
  evbs/src/cpp/rtps/writer/StatefulWriter.cpp \
  evbs/src/cpp/discovery/database/DiscoveryDataBase.cpp \
  evbs/src/cpp/xmlparser/XMLParserPart.cpp \
  evbs/src/cpp/transport/ChannelResource.cpp \
  evbs/src/cpp/security/authentication/PKIDH.cpp \
  evbs/src/cpp/utils/StringMatching.cpp \
  framework/vmw/src/domain/DomainParticipantImpl.cpp \
  framework/vui/src/types/VBSDynamicData.cpp \
  utils/src/deps/dynamic-types/DynamicData.cpp \
  rpc/src/transports/dds/RpcRtpsTransport.cxx \
  rpc/src/transports/dds/RpcRtpsTransportPubSubTypes.cxx \
  rpc/src/transports/TCPProxyTransport.cpp \
  dsf/src/unimem/libunimem/src/shm_heap_wrapper.c
do
  echo "===== $f ====="
  head -20 "$f" 2>/dev/null
  echo
done

echo "===== utils/src 一级 ====="
ls utils/src/
echo
echo "===== utils/src/deps 全部目录 ====="
find utils/src/deps -maxdepth 2 -type d 2>/dev/null
echo
echo "===== rpc/src 全部目录 ====="
find rpc/src -maxdepth 3 -type d
