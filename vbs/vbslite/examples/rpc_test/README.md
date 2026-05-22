# 描述

本示例演示了通过TCP进行RPC通信的配置和使用

# 注意

在config.h中修改与RPC相关的配置参数：

1. 修改RPC服务器的IP地址

   #define RPC_SRV_ADDR	"127.0.0.1"

   #define RPC_SRV_PORT	7310

2. 修改RPC服务器的最大连接数

   #define RPC_SRV_CNCT	5

# 编译

## Server

```
$ source build/envsetup.sh
$ lunch linux				# 选择Linux平台
$ make rpc_test_server
```

## Client

```
$ source build/envsetup.sh
$ lunch linux				# 选择Linux平台
$ make rpc_test_client
```

# 运行

## Server

```
$ ./rpc_test_server
```

## client

```
$ ./rpc_test_client
```

成功运行的标志：打印出“Run successfully”日志

# 终止

按 ctrl+c 终止程序
