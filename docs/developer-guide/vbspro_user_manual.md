# VBSPro 开发者手册

## 1. 简介

VBSPro运行在Linux等智能OS中，支持C++API，包含Pub/Sub和RPC两种通信模型

## 2. 代码目录介绍

* [dsf目录](https://gitee.com/haloos/vbspro_dsf/blob/master/README.md)
* [evbs目录](https://gitee.com/haloos/vbspro_evbs/blob/master/README.md)
* [examples目录](https://gitee.com/haloos/vbspro_examples/blob/master/README.md)
* [framework目录](https://gitee.com/haloos/vbspro_framework/blob/master/README.md)
* [rpc目录](https://gitee.com/haloos/vbspro_rpc/blob/master/README.md)
* [thirdparty目录](https://gitee.com/haloos/vbspro_thirdparty/blob/master/README.md)
* [idlgen目录](https://gitee.com/haloos/vbspro_tools_idlgen/blob/master/README.md)
* [daemon目录](https://gitee.com/haloos/vbspro_tools_daemon/blob/master/README.md)
* [vbsauth目录](https://gitee.com/haloos/vbspro_vbsauth/blob/master/README.md)
* [utils目录](https://gitee.com/haloos/vbspro_utils/blob/master/README.md)
* [build目录](https://gitee.com/haloos/vbspro_build/blob/master/README.md)

## 3. 功能介绍

* **内置发现服务器。** 基于对现有发布者和订阅者的动态发现，无需连接或设置任何服务器。此外，还支持中心化服务发现。
* **支持多种** **Qos** 。实现各种场景下灵活配置尽力或者可靠传输。
* **自适应传输。** 实现了无需配置传输协议自适应选择高性能的传输协议。当前版本实现了三种传输协议：UDPv4、UDS 和 SHM（共享内存）。
* **安全性。** 可配置为安全通信。为此，它实现了三个级别的可插拔安全性：远程参与者的身份验证、实体的访问控制和数据加密。
* **应用程序可移植性。DDS**规范包含一个特定于平台的 IDL 映射，允许使用 DDS 的应用程序仅通过重新编译即可在 DDS 实现之间切换。
* **易诊断。** 配有诊断工具可以实时查看发现状态，减少定位问题难度。
* **高性能。** SHM采用优化协议实现低时延低负载。

## 4. 配置流程

* [VBSPro 快速开始](https://gitee.com/haloos/vbs/blob/master/developer-guide/vbspro_quick_start.md)

## 5. 示例教程

* [VBSPro 示例教程](https://gitee.com/haloos/vbs/blob/master/developer-guide/vbspro_examples.md)

## 6. 配置项参考文档

* [VBSPro XML工具配置文档](https://gitee.com/haloos/vbs/blob/master/developer-guide/vbspro_xml_config.md)
* [VBSPro IDL工具配置文档](https://gitee.com/haloos/vbs/blob/master/developer-guide/vbspro_idl_config.md)

## 7. API参考连接

* [VBSPro接口文档](https://gitee.com/haloos/vbs/blob/master/developer-guide/vbspro_api.md)
