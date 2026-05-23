# VBSPro示例教程

## 1. 示例介绍

在examples仓库下，本项目介绍3种场景的使用示例，涵盖了自适应传输通信、安全通信、 RPC通信等场景。

* TransportExample: 自适应传输通信示例，此例展示了系统能根据通信节点的相对位置，动态选择最优底层传输协议，确保高效通信。
* SecureExample: 安全通信示例，此例展示安全通信配置和使用方法。
* RpcExample：RPC示例，此例展示请求/响应通信模式的配置/使用。

## 2. 示例编译

以TransportExample举例，在linux平台其编译方式如下。

```Plain
sudo ./cmake-build.sh install
```

## 3. 示例实操

### 3.1. TransportExample

#### 3.1.1. 概述

Auto模式下通信双方无需配置协议，系统自动选择最优传输路径。

* 同进程/同主机优先共享内存
* 跨主机自动切换高效以太协议

#### 3.1.2. 操作流程

首先，需要每个SOC启动中心化服务发现程序。

```Plain
sudo mkdir -p /dev/socket/vbs
sudo chmod 777 /dev/socket/vbs
cd <your_install_dir>/tool
./DServer
```

其次，部署共享内存运行环境。如果需要使用 SOC 内部共享内存(Shared Memory) 的的高效通信方案，需要在系统中加载DSF驱动模块。如果未加载该驱动，系统将在 SOC 内部自动降级为 UNIX Domain Socket 通信机制（此为 Linux 系统的内置 IPC 方案）。

```Shell
$ # 驱动源码路径如下：
$ haloosspace/ados/kernel/drivers/dma-buf/vbs-heap/unimem/
#############
$ # 编译安装
$ make
$ sudo insmod um_heap.ko
$ sudo chmod 777 /dev/unimem_heap/system
```

最后，分别启动pub端和sub端程序。

* pub端

```Plain
cd <your_install_dir>/examples
export LD_LIBRARY_PATH=<your_install_dir>/lib
./TransportExample publisher
```

* sub端

```Plain
cd <your_install_dir>/examples
export LD_LIBRARY_PATH=<your_install_dir>/lib
./TransportExample subscriber
```

#### 3.1.3. 结果展示

无论sub和pub是否在同一个SOC上，sub均收到pub发送的数据。

### 3.2. SecureExample

#### 3.2.1. 概述

安全通信框架的示例扩展，展示了 VBS 对身份认证机制的优化。该示例聚焦于节点间的身份认证过程，通过改进认证插件、增强挑战响应逻辑和提高兼容性，提升了安全会话建立的效率与鲁棒性。

身份认证管理：其目的是确认参与者的本身。只有配置了相同根CA签发的证书的设备才能进行相互通信。

XML配置示例：

```XML
  <participant profile_name="sub_participant_profile" is_default_profile="true">
            <rtps>
                <propertiesPolicy>
                    <properties>
                        <!-- Activate DDS:Auth:PKI-DH plugin -->
                        <property>
                            <name>dds.sec.auth.plugin</name>
                            <value>builtin.PKI-DH</value>
                        </property>
                        <!-- Configure DDS:Auth:PKI-DH plugin -->
                        <property>
                            <name>dds.sec.auth.builtin.PKI-DH.identity_ca</name>
                            <value>liddsauth://security/LiDDS_cacert.pem</value>
                        </property>
                        <property>
                            <name>dds.sec.auth.builtin.PKI-DH.identity_certificate</name>
                            <value>liddsauth://security/LiDDS_device_cert.pem</value>
                        </property>
                        <property>
                            <name>dds.sec.auth.builtin.PKI-DH.private_key</name>
                            <value>liddsauth://security/LiDDS_device_key.pem</value>
                        </property>
                    </properties>
                </propertiesPolicy>
            </rtps>
</participant>
```

#### 3.2.2. 操作流程

首先，需要启动中心化服务发现程序。

```Plain
sudo mkdir -p /dev/socket/vbs
sudo chmod 777 /dev/socket/vbs
cd <your_install_dir>/tool
./DServer
```

其次，分别启动pub端和sub端程序。

* pub端

```Plain
cd <your_install_dir>/examples
export LD_LIBRARY_PATH=<your_install_dir>/lib
 ./SecureExample -pub -xml secure_auth_client.xml //认证示例
```

* sub端

```Plain
cd <your_install_dir>/examples
export LD_LIBRARY_PATH=<your_install_dir>/lib
 ./SecureExample -sub -xml secure_auth_client.xml
```

#### 3.2.3. 结果展示

安全验证通过，sub均收到pub发送的数据。

### 3.3. RpcExample

#### 3.3.1. 概述

该示例展示了如何实现同步请求调用、异步请求调用、异步流式请求（单请求多响应）调用及请求不回复调用。

#### 3.3.2. 操作流程

依次启动server端程序和client端程序。

* server端

```Shell
cd <your_install_dir>/examples/rpc
export LD_LIBRARY_PATH=<your_install_dir>/lib
./RpcDemoServer
```

* client端

```Shell
cd <your_install_dir>/examples/rpc
export LD_LIBRARY_PATH=<your_install_dir>/lib
./RpcDemoClient
```

#### 3.3.3. 结果展示

四种请求模式下，client均能成功发送请求，server能够计算出正确结果，client能够收到预期响应
