# VBSPRO IDL-GEN 使用说明书

## 环境部署

### linux java环境部署

注意：如果编译版本报错过低，也需要装11版本的，使用的时候配置/etc/profile控制java_home版本。

```Plain
sudo apt install openjdk-8-jdk
java -version
sudo vim /etc/profile
尾部添加下两行，具体路径根据自己安装路径决定
export JAVA_HOME="/usr/lib/jvm/java-1.8.0-openjdk-amd64/"
export PATH=$JAVA_HOME/bin:$PATH
保存以后
source /etc/profile
```

若需要安装11版本的java，则参考以下命令:

```C++
sudo apt install openjdk-11-jdk
sudo vim /etc/profile
最下面添加以下两行，具体的JAVA_HOME按照自己安装的路径进行修改
export JAVA_HOME="/usr/lib/jvm/java-1.11.0-openjdk-amd64/"
export PATH=$JAVA_HOME/bin:$PATH
保存以后
source /etc/profile
```

### 工具编译

* 进入idl工具路径：`cd tools/idlgen`
* 配置output path：`export IDLGEN_OUTPUT_PATH=share/idlgen/java`
* 执行构建：`./gradlew assemble`

## 命令行选项详解

### IDL-GEN命令详情

```Bash
命令详情

产物类型：DDS cpp vbs
./idlgen -language c++ -type DDS -replace -vbs -cs -example CMake -d 【代码输出路径】 【idl文件所在路径】

产物类型：支持动态类型发现 DDS cpp vbs-framework
./idlgen -language c++ -type DDS -typeobject -replace -vbs -cs -example CMake -d 【代码输出路径】 【idl文件所在路径】

产物类型：RPC cpp
./idlgen -language c++ -type RPC -replace -vbs -example CMake -d 【代码输出路径】 【idl文件所在路径】
```

### 常用的预选项

```Plain
常用预选项
-vbs                                  vbs接口启用预选项
-ppPath [path]                        预编译器路径预选项
-replace                              是否开启覆盖替换
-language c++/java/cj/xml/rust        语言选择预选项 （忽略大小写）        
-sharedLib                            配合-example使用，cmake文件产物支持动态库生产
-genhpp                               hpp后缀头文件支持预选项
-ppDisable                            禁用预编译器（预编译器用于处理idl文件中的#include内容）
-ppPath                               预编译器路径（不加预选项默认用环境变量）
-cs                                   IDL 语法应用区分大小写的匹配，开启后更宽容
-typeobject                           生成 TypeObject 文件以自动将类型注册为动态，部分 idl 文件中需要将一些数据类型定义为动态，此时需要添加该选项
-example                              添加该选项可以为生成的源代码生成 main（）函数，将生成的代码可无需调试直接编译便可运行(RPC代码需完善对应用户接口，详情参照RPC使用)
-typeAlias                            生产数据类型和pubsubtypes相通的代码内容
-singleLineOutput                     重定向到流以单行输出
-outOneXml                            配合xml生产落盘使用，开启多个idl输出单一allxml.xml
-I [included idl path]                当被includeidl和主idl不在一个路径时，可以使用-I指导被include idl路径   
-bigAlignment                         配合长seq使用，size_t->int64_t   
-enableExtensions                     开启xcdr，开启后支持@mutable、@appendable、@final、@id和@optional标签 ,只适用与-type DDS模式
-notUseRandomNumber                   开启，头文件保护宏不再携带随机数
-notUseRecursionFind                  开启，则通过路径导入idl不会递归遍历子目录，只会遍历传入路径当层目录（路径导入暂时只支持cpp代码生产）
-genBoth                              开启，则生产rpc和dds可通用的数据结构
-genExtraNamespace [ExtraNamespace]   启用，则将额外命名空间注入到产物文件，目前只适用于dds cpp 
-HeapAllocationStrategy [limit size]  开启，则根据后面设置的长度，将idl中超过大小的对象进行堆管理，无需用户手动指针维护，大幅增加复杂类型下的移动构造和移动赋值速度，seq、map和不定长string不会额外堆管理，因为本就是堆管理的。不适用于@optional标签；
```
