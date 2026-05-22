# 描述

此示例展示了除一些带有私有成员的接口外，所有RTE层接口的使用。带有私有成员的接口在multi_topic_test示例中进行了演示

# 注意

有两种方法可以修改IP地址：
	1. 在XML文件中修改IP地址
		例如：`<address>`172.31.3.71 `</address>`
	2. 在终端中修改IP地址
		例如：export MVBS_LOCATOR_INFO=172.31.3.71/24

# 编译

## app1

```
$ source build/envsetup.sh
$ lunch linux				# select Linux platform
$ make rte_interface_test_pub
```

## app2

```
$ source build/envsetup.sh
$ lunch linux				# select Linux platform
$ make rte_interface_test_sub
```

# 运行

## app1

```
$ ./rte_interface_test_pub
```

## app2

```
$ ./rte_interface_test_sub
```

成功运行的标志：打印出“Run successfully”日志

# 终止

按 ctrl+c 终止程序
