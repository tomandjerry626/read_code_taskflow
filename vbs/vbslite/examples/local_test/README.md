# 描述

本示例演示了域内通信（本地通信）的配置和使用

# 注意

- 有两种方法可以修改IP地址：

  1. 在XML文件中修改IP地址

     例如：`<address>`172.31.3.71 `</address>`

  2. 在终端中修改IP地址

     例如：export MVBS_LOCATOR_INFO=172.31.3.71/24

- 本地通信的配置条件：
  - XML文件中reader和writer的topic、type、qos配置相同

# 编译

```
$ source build/envsetup.sh
$ lunch linux				# 选择Linux平台
$ make local_test_app
```

# 运行

```
$ ./local_test_app
```

成功运行的标志：打印出“Run successfully”日志

# 终止

按 ctrl+c 终止程序
