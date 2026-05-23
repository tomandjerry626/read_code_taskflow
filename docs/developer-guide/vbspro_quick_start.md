# VBSPro快速开始

## 1. 代码下载

### 1.1. 开发环境

Linux系统，推荐开发环境：Ubuntu 20.04

### 1.2. 安装git-repo工具

1.运行以下命令安装repo工具

```Plain
sudo apt install repo
```

2.运行 repo --version，显示版本号即安装成功

### 1.3. 下载代码

1.生成/添加ssh密钥，请按[gitee ssh密钥添加流程](https://gitee.com/help/articles/4181#article-header0)进行
2.配置git

```Plain
git config --global user.name "替换为您的名字"
git config --global user.email "替换为您的邮箱"
```

3.切换到您存放代码的目录下，运行如下脚本下载代码

```Plain
mkdir vbsprospace
cd vbsprospace
rm -rf ./.repo/
repo init -u git@gitee.com:haloos/manifests.git -b master -m vbs.xml
repo sync
repo start local --all
```

## 2. 编译依赖

* 编译执行命令查看帮助

```Java
./cmake-build.sh -h
```

* VBS 构建需要 OpenSSL 1.1

```Java
sudo apt-get update
sudo apt-get install libssl-dev
sudo apt-get install libssl1.1
```

## 3. 开发流程

* 配置 profile 文件
* 定义 IDL数据类型
* 调用 idlgen 工具生成数据接口源码
* 编写应用程序

## 4. 典型应用

### 4.1. 编写一个DDS应用

#### 4.1.1.  编写配置文件

pub.xml

```XML
<dds>
    <profiles>
        <participant profile_name="test_pub_participant">
            <domainId>0</domainId>
        </participant>
        <topic profile_name="HelloWorldTopic">
        </topic>
        <data_writer profile_name="test_writer">         
            <reliability>
                <kind>RELIABLE</kind>
            </reliability>           
        </data_writer>
    </profiles>
</dds>
```

sub.xml

```XML
<dds>
    <profiles>
        <participant profile_name="test_sub_participant">
            <domainId>0</domainId>
        </participant>
        <topic profile_name="HelloWorldTopic">
        </topic>
        <data_reader profile_name="test_reader">
            <reliability>
                <kind>RELIABLE</kind>
            </reliability>           
        </data_reader>
    </profiles>
</dds> 
```

#### 4.1.2. 定义Topic数据类型

HelloWorld.idl

```C++
struct HelloWorld{
    unsigned long index;
    string message;
};
```

#### 4.1.3. 调用 idlgen 工具生成数据接口源码

```Plain
./idlgen -type DDS -d gen_code/ -example CMake -test -typeobject HelloWorld.idl
```

生成产物：

```Plain
HelloWorld.cxx
HelloWorld.h
HelloWorldPubSubType.cxx
HelloWorldPubSubTypes.h
```

#### 4.1.4.  编写应用程序

pub段代码实例

```C++
DomainParticipant* participant_ = 
    DomainParticipantFactory::get_instance()->create_participant("sub.xml", "test_pub_participant");
    Topic* topic_ = participant_->create_topic("HelloWorldTopic","HelloWorld","HelloWorldTopic");
    DataWriter* writer_ = participant_->create_data_writer(topic_,"test_writer",&listener_);
    HelloWorld data;
    while (1) {
        writer_->write(&data);
        std::this_thread::sleep_for(std::chrono::milliseconds(1000));
    }
```

sub段代码实例

```C++
class SubListener : public vbs::DataReaderListener{
    public:SubListener() {}
    ~SubListener() {}
    void on_data_available(vbs::DataReader* reader) override;
}listener_;

void SubListener::on_data_available(vbs::DataReader* reader){
    vbs::dds::LoanableCollection<HelloWorld, std::false_type> st;
    vbs::dds::SampleInfo info;
    reader->take(&st, &info);
}

DomainParticipant* participant_ = 
    DomainParticipantFactory::get_instance()->create_participant("sub.xml", "test_sub_participant");
Topic* topic_ = participant_->create_topic("HelloWorldTopic","HelloWorld","HelloWorldTopic");
DataReader* reader_ = participant_->create_data_reader(topic_,"test_reader",&_listener); 
```

### 4.2. 编写一个RPC应用

#### 4.2.1.  编写配置文件

server.xml

```XML
<vbs>
    <rpc>
        <rpc_service profile_name="RpcServiceLo">
            <transport>TCP</transport>
            <ip>127.0.0.1:7410</ip>
            <threadpool_size>5</threadpool_size>
            <service_name>IDL</service_name>
        </rpc_service>
        <rpc_server profile_name="RpcDemo">
            <rpc_service>RpcServiceLo</rpc_service>
            <interface_name>RpcDemo</interface_name>
        </rpc_server>
        <rpc_log>
            <level>Error</level>
        </rpc_log>
    </rpc>
</vbs>
```

client.xml

```XML
<vbs>
    <rpc>
        <rpc_service_proxy profile_name="RpcProxyLo">
            <transport>TCP</transport>
            <server_ip>127.0.0.1:7410</server_ip>
            <proxy_name>IDL</proxy_name>
        </rpc_service_proxy>
        <rpc_client profile_name="RpcDemo">
            <rpc_service_proxy>RpcProxyLo</rpc_service_proxy>
            <interface_name>RpcDemo</interface_name>
        </rpc_client>
        <rpc_log>
            <level>Error</level>
        </rpc_log>
    </rpc>
</vbs>
```

#### 4.2.2. 定义数据类型及方法

IDL文件中包含和远程过程调用方法名称和消息结构体定义：

```C++
// modules是若干interface的集合，是C++中命名空间的抽象，可不配置
module MODULE {

// 用户自行在统一请求/响应结构体内定义用于服务操作的in/out参数。这两个参数必须为结构体类型。
struct my_request {
    long value1;
};

struct my_response {
    long value2;
};

// interface是若干operation的集合，是client或server的抽象。
interface INTERFACE {
    // 具体的RPC操作，对应client端调用接口及server端服务回调函数，是函数接口的抽象。
    // 函数入参分为in和out参数：in和out数量最多为1，可支持无参数/仅入参/仅出参。
    // 可配置int32_t类型的返回值（由用户自定义）。
    @method void OPERATION1(in my_response req, out my_response res);
    @method void OPERATION2();
    @method void OPERATION3(in my_request req);
    @method void OPERATION4(out my_response res);
    @method int32_t OPERATION5(in my_response req, out my_response res);
};

}
```

#### 4.2.3. 调用 idlgen 工具生成数据接口源码

```Plain
./idlgen -language c++ -type RPC -replace -vbs -cs -example CMake -d 【代码输出路径】 【idl文件所在路径】
```

最终生成文件如下所示，其中XXXX为idl文件名称：

```C++
生成代码
├── CMakeLists.txt             //cmake编译，可自行修改
├── XXXX.idl                   //生成代码的IDL文件
├── XXXX.cxx                   //消息结构体相关实现
├── XXXX.h                     //消息结构体相关头文件
├── XXXXClientFactory.h        //ClientFactory定义
├── XXXXClient.h               //client类和server_obj类定义
├── XXXXServerImplExample.cxx  //server服务回调函数实现, 用户自行编码
├── XXXXServerImpl.h           //server服务对象头文件
└── 其余IDL辅助文件无需关注
```

#### 4.2.4.  编写应用程序

server：

```C++
#include <rpc/server/RpcServer.h>
#include <rpc/server/RpcServerFactory.h>
#include "XXXXServerImpl.h" //该头文件为使用IDL生成的子类头文件

RpcServerFactory my_ServerFactory;

//XMLPath.xml为RPC配置XML路径，ProfileName为XML中配置的server的profile_name
RpcServer *my_Server = my_ServerFactory.CreateRpcServer("XMLPath.xml", "ProfileName");

//ProfileName为XML中配置的server的profile_name，用于server和服务对象相互匹配
INTERFACE_Impl *my_ServerImpl = new INTERFACE_Impl("ProfileName");

//注册服务对象到对应server，之后二者将相互绑定，注意服务对象的生命周期不能小于server的生命周期
my_Server->register_impl(my_ServerImpl);

...

//销毁一个server，销毁操作后指针将置空, 该接口会自动等待所有进行中的请求处理完毕后再进行销毁操作
my_ServerFactory.DestroyRpcServer(my_Server);

delete my_ServerImpl; //释放服务对象资源，该操作必须晚于销毁server
```

```C++
class INTERFACE_Impl : public server::RpcServerImpl {
    //以下函数由用户实现
    void on_exception_detected(int32_t error_number, uint32_t conn_id);
    void OPERATION(ServerContext *context, RpcMessageType *request,
                                           RpcMessageType *response);
};

//server异常上报回调，当前仅有连接断开
//每个服务对象仅有一个on_exception_detected，conn_id用于区分是哪一条连接上的client下线
void INTERFACE_Impl::on_exception_detected(int32_t error_number, uint32_t conn_id)
{
    //解析错误码，对相关conn_id的连接进行处理
}

//server具体服务回调函数，由用户自行实现
int32_t INTERFACE_Impl::OPERATION(ServerContext *context,
                                  RpcMessageType *request, RpcMessageType *response)
{
    //入参和出参为父类指针，由用户自行转换为对应的参数类型
    REQDATA *req = dynamic_cast<REQDATA*>(request);//转换为子类入参

    //用户自行实现,请求类型目前有四种：SYNC、ASYNC、FIRE_AND_FORGET、EVENT

    if (context.req_mode == RequestMode::SYNC) {

    } else if (context.req_mode == RequestMode::ASYNC {
//连接conn_id用于异步回复区分不同连接的client，只要连接没有断开，每次client的请求的连接id都保持一致
//请求req_id用于区分同一连接上的不同请求
        srv->send_async(context->conn_id, context->req_id, "OPERATION", &response, 
                        ret，StreamStatus::COMPLETE);
    } ...

    return ret; //返回用户自定义的返回值（如果有）
}
```

client：

```C++
//client
#include "XXXXClient.h"        //该头文件为使用IDL生成的子类头文件
#include "XXXXClientFactory.h" //该头文件为使用IDL生成的子类头文件

IDLFactory my_ClientFactory; //这个工厂类是RpcClientFactory类的子类

//参数XMLPath.xml为RPC配置XML路径，ProfileName为XML中配置的client的profile_name
//该接口内部自动发起TCP/UDS连接，若连接未建立则底层自动间隔一段时间进行重连
RpcClient *Client = my_ClientFactory.CreateRpcClient("XMLPath.xml", "ProfileName");

INTERFACEClient* my_Client = static_cast<INTERFACEClient*>(Client);

INTERFACEServerObj *my_ServerObj = my_Client->get_serverobj();

REQDATA req_data;
RESDATA res_data;

//发起同步请求，该接口将会阻塞
my_ServerObj->OPERATION(&req_data, &res_data，timeout);

//发起异步请求，该接口不会阻塞，收到响应后注册的回调函数将会被调用
my_ServerObj->OPERATION(&req_data, OPERATION_cb, timeout);

//发起Fire&Forget请求，该接口不会阻塞，不会收到响应
my_ServerObj->OPERATION(&req_data);
...

//销毁client，注意这里由于继承关系，my_Client仅能进行销毁操作，指针无法置空
my_ClientFactory.DestroyRpcClient(my_Client);
```

```C++
//client异步请求回调函数,该回调函数由用户自行定义
void OPERATION_cb(int32_t ret, RpcMessageType *response)
{

    //回调函数内先检查返回值ret, 随后将父类消息response转换为RESDATA类型（即具体的出参）
    RESDATA *res = dynamic_cast<RESDATA*>(response);

    //进行出参相应处理
}
```
