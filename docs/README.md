# VBS文档仓库说明

## 1. 文档仓库简介

本仓库是VBS的综合文档中心，专为开发者、集成商及用户提供一站式技术支持。文档内容涵盖API参考、快速入门、示例教程和开发者手册，旨在帮助用户高效入门并深入理解通信总线。

| **文档类型** | **内容简介**                                            | **快速跳转链接**                                     |
| ------------------ | ------------------------------------------------------------- | ---------------------------------------------------------- |
| VBS概览            | 概览VBS的核心特性与功能                                       | [OVERVIEW](./OVERVIEW.md)                                     |
| VBSPro开发者手册   | 提供VBSPro的详尽功能说明，帮助用户深入理解功能定义            | [VBSPro开发者手册](./developer-guide/vbspro_user_manual.md)   |
| VBSPro快速开始     | 提供VBSPro代码获取方式、环境配置流程以及开发示例              | [VBSPro快速开始](./developer-guide/vbspro_quick_start.md)     |
| VBSPro示例教程     | 提供VBSPro在不同场景下的使用示例和教程                        | [VBSPro示例教程](./developer-guide/vbspro_examples.md)        |
| VBSPro XML工具     | 提供VBSPro XML配置参数说明，便于用户根据需求定义不同的Qos     | [VBSPro XML工具](./developer-guide/vbspro_xml_config.md)      |
| VBSPro IDL工具     | 提供VBSPro IDL关键字的详细说明，便于用户自定义IDL配置文件     | [VBSPro IDL工具](./developer-guide/vbspro_idl_config.md)      |
| VBSPro API接口     | 提供VBSPro API详细的说明和使用示例，方便用户快速使用          | [VBSPro API接口](./developer-guide/vbspro_api.md)             |
| VBSLite开发者手册  | 提供VBSLite的详尽功能说明，帮助用户深入理解功能定义           | [VBSLite开发者手册](./developer-guide/vbslite_user_manual.md) |
| VBSLite快速开始    | 提供VBSLite代码获取方式、环境配置流程以及开发示例             | [VBSLite快速开始](./developer-guide/vbslite_quick_start.md)   |
| VBSLite示例教程    | 提供VBSLite在不同场景下的使用示例和教程                       | [VBSLite示例教程](./developer-guide/vbslite_examples.md)      |
| VBSLite 轻量化实践 | 展示VBSLite轻量化方面（包含低开销、低时延、高可靠）的创新实践 | [VBSLite轻量化实践](./developer-guide/vbslite_practice.md)           |
| VBSLite XML工具    | 提供VBSLite XML配置参数说明，便于用户根据需求定义不同的Qos    | [VBSLite XML工具](./developer-guide/vbslite_xml_config.md)    |
| VBSLite IDL工具    | 提供VBSLite IDL关键字的详细说明，便于用户自定义IDL配置文件    | [VBSLite IDL工具](./developer-guide/vbslite_idl_config.md)    |
| VBSLite API接口    | 提供VBSLite API详细的说明和使用示例，方便用户快速使用         | [VBSLite 应用层API接口](./developer-guide/vbslite_api.md)           |
| VBSLite适配层接口  | 提供VBSLite（MVBS）跨平台移植所需适配层接口说明               | [VBSLite 适配层API接口](./developer-guide/vbslite_adapter_interface.md) |

## 2. 文档目录

VBS文档在haloosspace/vbs/docs目录下，目录结构如下图所示：

```Plain
docs
├── OVERVIEW.md                 # VBSLite概览
├── README.md                   # docs目录描述文档
├── developer-guide             # VBSLite 开发者文档目录
│   ├── vbslite_adapter_interface.md  # VBSLite 适配层接口
│   ├── vbslite_examples.md     # VBSLite 示例教程
│   ├── vbslite_idl_config.md   # VBSLite IDL配置工具文档
│   ├── vbslite_quick_start.md  # VBSLite 快速开始
│   ├── vbslite_user_manual.md  # VBSLite 开发者手册
│   ├── vbslite_api.md          # VBSLite 接口文档
│   ├── vbslite_practice.md     # VBSLite 轻量化实践展示
│   ├── vbslite_xml_config.md   # VBSLite XML配置工具文档
|   ├── vbspro_examples.md      # VBSPro 示例教程
|   ├── vbspro_idl_config.md    # VBSPro IDL配置工具文档
|   ├── vbspro_quick_start.md   # VBSPro 快速开始
|   ├── vbspro_user_manual.md   # VBSPro 开发者手册
|   ├── vbspro_api.md           # VBSPro 接口文档
|   └── vbspro_xml_config.md    # VBSPro XML配置工具文档
└── _static/image               # 文档所使用的所有图片
```
