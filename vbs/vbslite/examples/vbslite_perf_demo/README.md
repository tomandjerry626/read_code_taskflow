# 描述

本示例演示了一种性能测试的方法，主要展示300个topic下的内存、时延和丢包率结果,需要用到tool目录下的配套工具

详细使用方法参考[车载通信总线轻量化创新实践](https://gitee.com/haloos/vbs/blob/master/developer-guide/vbslite_practice.md)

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
$ lunch linux				# 选择Linux平台
$ make vbslite_perf_demo_app1
```

## app2

```
$ source build/envsetup.sh
$ lunch linux				# 选择Linux平台
$ make vbslite_perf_demo_app2
```

# 运行

## app1

```
$ ./vbslite_perf_demo_app1

注：
1. log打印输出在app1
2. 如果需要图形化观看结果展示，可将输出结果保存到log文件中，如./vbslite_perf_demo_app1 > perf_monitor_tool/log.txt 
   然后在perf_monitor_tool目录下运行python ./vbslite_open_source_demo_system.py -f ./log.txt
```

## app2

```
$ ./vbslite_perf_demo_app2
```
