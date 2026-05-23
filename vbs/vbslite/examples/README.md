# vbslite_examples代码仓库说明

## 1. 仓库代码简介

本仓库介绍了VBSLite工程的7种使用场景，涵盖了本地通信、UDP通信、RPC通信、多topic通信、vbspro互通等场景

## 2. 代码目录

vbslite_examples源代码在haloosspace/vbs/vbslite/examples目录下，目录结构如下图所示：

```shell
examples
├── com_with_vbspro         # 与vbspro互通示例
├── idl                     # IDL文件
├── local_test              # 本地通信示例
├── multi_topic_test        # 多topic通信示例
├── vbslite_perf_demo       # 性能测试示例
├── rpc_test                # RPC通信示例
├── rte_interface_test      # 接口使用示例
├── perf_monitor_tool       # 性能监控工具
├── udp_test                # UDP通信示例
├── Makefile                # examples仓库的Makefile
└── README.md               # examples仓库的README
```

## 3. 仓库使用入门

该仓库下有7个示例，每个示例的描述和使用方法请参考各个示例的README

- [互通示例](./com_with_vbspro/README.md)
- [本地通信示例](./local_test/README.md)
- [UDP通信示例](./udp_test/README.md)
- [多topic通信示例](./multi_topic_test/README.md)
- [接口使用示例](./rte_interface_test/README.md)
- [RPC通信示例](./rpc_test/README.md)
- [性能测试示例](./vbslite_perf_demo/README.md)
