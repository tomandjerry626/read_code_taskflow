# VBSPro XML工具配置文档

## 基本结构

```XML
<vbs>
    <dds>
        <profiles>
            <transport_descriptors>
                ...
            </transport_descriptors>
            <participant profile_name="example_participant_profile">
                ...
            </participant>
            <data_writer profile_name="example_writer_profile">
                ...
            </data_writer>
            <data_reader profile_name="example_reader_profile">
                ...
            </data_reader>
        </profiles>
    </dds>
    <rpc>
        <rpc_service profile_name="example_rpc_service_profile">
            ...
        </rpc_service>
        <rpc_server profile_name="example_rpc_server_profile">
            ...
        </rpc_server>
        <rpc_service_proxy profile_name="example_rpc_service_proxy_profile">
            ...
        </rpc_service_proxy>
        <rpc_client profile_name="example_rpc_client_profile">
            ...
        </rpc_client>
        <rpc_log>
            ...
        </rpc_log>
    </rpc>
</vbs>
```

| 根标签 | 一级标签          | 二级标签              | 使用说明                                        |          |
| ------ | ----------------- | --------------------- | ----------------------------------------------- | -------- |
| dds    |                   |                       |                                                 | 可不配置 |
|        | profiles          |                       |                                                 | 必配     |
|        |                   | transport_descriptors | 创建传输层模板                                  | 按需配置 |
|        |                   | participant           | 设置Participant相关属性，可设置多个该标签       | 按需配置 |
|        |                   | data_writer           | 设置DataWriter相关属性，可设置多个该标签        | 按需配置 |
|        |                   | data_reader           | 设置DataReader相关属性，可设置多个该标签        | 按需配置 |
| rpc    |                   |                       |                                                 |          |
|        | rpc_service       |                       | 设置rpc_service相关属性，可设置多个该标签       | 按需配置 |
|        | rpc_server        |                       | 设置rpc_server相关属性，可设置多个该标签        | 按需配置 |
|        | rpc_service_proxy |                       | 设置rpc_service_proxy相关属性，可设置多个该标签 | 按需配置 |
|        | rpc_client        |                       | 设置rpc_client相关属性，可设置多个该标签        | 按需配置 |
|        | rpc_log           |                       | 设置rpc日志级别                                 | 可不配置 |

## 传输层模板

### 设置UDP传输层模板

| 标签名称             | 父标签                | 子标签             | 参数标签 | 取值范围  | 使用说明                                                                                                                                                                                                                  |
| -------------------- | --------------------- | ------------------ | -------- | --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| transport_descriptor | transport_descriptors |                    |          |           | 可设置多个模板                                                                                                                                                                                                            |
|                      |                       | transport_id       |          | 字符串    | 设置该模板名称，必选项                                                                                                                                                                                                    |
|                      |                       | type               |          | UDPv4/SHM | 设置传输层协议，缺省UDPv4，必选项                                                                                                                                                                                         |
|                      |                       | interfaceWhiteList |          |           | 使能接口                                                                                                                                                                                                                  |
|                      |                       |                    | address  | A.B.C.D   | 可配置多个，新增配置网段，假如网卡地址为A.B.C.D/24，可以配置为A.B.C.0（需要配置为网卡的网段地址）。注意：默认只给第一个地址发送数据，假如需要双发，结合DataWriter的数据多发功能使用，不同的DataWriter可以使用不同的策略。 |

## Participant

### 设置participant所属域

| **标签** | **父标签** | **子标签** | **取值范围** | **使用说明**    |
| -------------- | ---------------- | ---------------- | ------------------ | --------------------- |
| domainId       | participant      | 无               | 0-127              | 指定participant的域ID |

### 设置静态发现协议远端xml

| **标签**    | **父标签** | **子标签** | **取值范围**     | **使用说明**                                                         |
| ----------------- | ---------------- | ---------------- | ---------------------- | -------------------------------------------------------------------------- |
| static_edp_config | participant/rtps | 无               | file://+文件名称字符串 | EDP标签设置为STATIC，并且设置远端endpoint属性的xml文件名称。默认动态发现。 |

### 设置用户层的传输层配置

| 标签名称             | 父标签                   | 子标签       | 参数标签 | 取值范围                              | 使用说明                                                                         |
| -------------------- | ------------------------ | ------------ | -------- | ------------------------------------- | -------------------------------------------------------------------------------- |
| userTransports       | participant/rtps         |              |          |                                       |                                                                                  |
|                      |                          | transport_id | 无       | 必须是<transport_descriptors>中定义的 | 设置用户数据使用的传输层属性，transport_descriptors中定义好的模板                |
| useBuiltinTransports | participant/rtps         | 无           | 无       | false或true                           | 指定除userTransports指定的传输层参数外，是否还使用内置的传输ip等参数，缺省值true |
| transport_type       | participant/rtps         | 无           | 无       | ALL或SHM或UDP或AUTO                   | 缺省AUTO                                                                         |
| use_client           | participant/rtps/builtin | 无           | 无       | true/false                            | 默认false，如果需要开启类型发现，则设为true                                      |
| use_server           | participant/rtps/builtin | 无           | 无       | true/false                            | 默认true，如果participant内的类型不需要被发现，则设为false                       |

### 设置发现协议属性

| 标签名称         | 父标签                   | 子标签                     | 下级子标签 | 参数标签 | 取值范围                              | 使用说明                                                                       |
| ---------------- | ------------------------ | -------------------------- | ---------- | -------- | ------------------------------------- | ------------------------------------------------------------------------------ |
| discovery_config | participant/rtps/builtin |                            |            |          |                                       |                                                                                |
|                  |                          | discoveryProtocol | 无         | 无       | NONE或SIMPLE或CLIENT或SERVER | 设置Participant的发现协议，缺省CLIENT，可以修改为SIMPLE                     |
|                  |                          | leaseDuration              | 无         |          |                                       | 设置远端participant的活跃超时周期                                              |
|                  |                          |                            |            | sec      | uint32内整数                          | 缺省100s                                                                       |
|                  |                          |                            |            | nanosec  | uint32内整数                          |                                                                                |
|                  |                          | leaseAnnouncement          | 无         |          |                                       | 设置announce报文发送周期                                                       |
|                  |                          |                            |            | sec      | uint32内整数                          | 缺省30s                                                                        |
|                  |                          |                            |            | nanosec  | uint32内整数                          |                                                                                |
|                  |                          | initialAnnouncements       | 无         |          |                                       | 设置初始化Announce通告报文个数与发包周期                                       |
|                  |                          |                            | count      | 无       | uint16内整数，缺省5个                 | 启动初期，以period为周期发送的通告报文个数                                     |
|                  |                          |                            | period     |          |                                       | 启动初期指定的count报文发送结束后，后续通告报文按leaseAnnouncement周期继续发送 |
|                  |                          |                            |            | sec      | uint32内整数                          | 缺省100ms                                                                      |
|                  |                          |                            |            | nanosec  | uint32内整数                          |                                                                                |

## DataWriter

### 设置Writer History策略

| 标签名称   | 父标签      | 子标签 | 参数标签 | 取值范围            | 使用说明                |
| ---------- | ----------- | ------ | -------- | ------------------- | ----------------------- |
| historyQos | data_writer |        |          |                     | 设置writer的history策略 |
|            |             |        | kind     | KEEP_ALL或KEEP_LAST |                         |
|            |             |        | depth    | uint32范围内整数    |                         |

### 设置Writer资源限制策略

| 标签名称          | 父标签      | 子标签 | 参数标签                 | 取值范围    | 使用说明                                                                                                                                       |
| ----------------- | ----------- | ------ | ------------------------ | ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| resourceLimitsQos | data_writer |        |                          |             | 设置writer的资源限制策略 ``配置限制：1)<max_samples> >= <max_samples_per_instance>.``2)HistoryQos中 `<depth>` <= <max_samples_per_instance>. |
|                   |             |        | max_samples              | int32内整数 | 最大sample个数                                                                                                                                 |
|                   |             |        | max_instances            | int32内整数 | WITH_KEY的topic，最大instance个数                                                                                                              |
|                   |             |        | max_samples_per_instance | int32内整数 | 单instance最大sample个数                                                                                                                       |

### 设置Writer Durability策略

| 标签名称   | 父标签      | 子标签 | 参数标签 | 取值范围                  | 使用说明                                                                                      |
| ---------- | ----------- | ------ | -------- | ------------------------- | --------------------------------------------------------------------------------------------- |
| durability | data_writer |        |          |                           | 设置writer的durability策略                                                                    |
|            |             |        | kind     | VOLATILE或TRANSIENT_LOCAL | 缺省值TRANSIENT_LOCAL。该功能需要和reliable一起配合使用，才会向后加入的reader发送之前的数据。 |

### 设置Writer Reliability策略

| 标签名称    | 父标签      | 子标签            | 参数标签 | 取值范围              | 使用说明                                                                |
| ----------- | ----------- | ----------------- | -------- | --------------------- | ----------------------------------------------------------------------- |
| reliability | data_writer |                   |          |                       | 设置writer的reliablity策略                                              |
|             |             | kind              |          | BEST_EFFORT或RELIABLE | 缺省值BEST_EFFORT。如果配置 BEST_EFFORT，建议durability配置为VOLATILE。 |
|             |             | max_blocking_time |          |                       | 设置发包时用户最大等待时间                                              |
|             |             |                   | sec      |                       |                                                                         |
|             |             |                   | nanosec  |                       |                                                                         |

### 设置PublishMode策略

| 标签名称    | 父标签      | 子标签 | 参数标签           | 取值范围                            | 使用说明                 |
| ----------- | ----------- | ------ | ------------------ | ----------------------------------- | ------------------------ |
| publishMode | data_writer |        |                    | allocated_samples                   | 设置writer的发布模式策略 |
|             |             |        | kind               | SYNCHRONOUS或ASYNCHRONOUS           | 缺省同步                 |
|             |             |        | flowControllerName | 字符串，participant中创建的流控模板 | 流控模板名称，非必选     |

### 设置Deadline策略

| 标签名称 | 父标签      | 子标签 | 参数标签 | 取值范围     | 使用说明                 |
| -------- | ----------- | ------ | -------- | ------------ | ------------------------ |
| deadline | data_writer |        |          |              | 设置writer的deadline策略 |
|          |             | period |          |              | 缺省无限                 |
|          |             |        | sec      | uint32内整数 |                          |
|          |             |        | nanosec  | uint32内整数 |                          |

### 设置E2E策略

| 标签名称                | 父标签      | 子标签 | 参数标签 | 取值范围     | 使用说明                        |
| ----------------------- | ----------- | ------ | -------- | ------------ | ------------------------------- |
| e2e_protection          | data_writer |        |          | bool         | 设置writer的E2E开关             |
| e2e_p04_minDataLength   | data_writer |        |          | uint16内整数 | 设置writer的E2E minDataLength   |
| e2e_p04_maxDataLength   | data_writer |        |          | uint16内整数 | 设置writer的E2E maxDataLength   |
| e2e_p04_maxDeltaCounter | data_writer |        |          | uint16内整数 | 设置writer的E2E maxDeltaCounter |

### 设置LifeSpan策略

| 标签名称 | 父标签      | 子标签   | 参数标签 | 取值范围     | 使用说明                 |
| -------- | ----------- | -------- | -------- | ------------ | ------------------------ |
| lifespan | data_writer |          |          |              | 设置writer的lifespan策略 |
|          |             | duration |          |              | 缺省无限                 |
|          |             |          | sec      | uint32内整数 |                          |
|          |             |          | nanosec  | uint32内整数 |                          |

### 设置Ownership策略

| 标签名称  | 父标签      | 子标签 | 参数标签 | 取值范围          | 使用说明                  |
| --------- | ----------- | ------ | -------- | ----------------- | ------------------------- |
| ownership | data_writer |        |          |                   | 设置writer的ownership策略 |
|           |             |        | kind     | SHARED或EXCLUSIVE | 缺省SHARED                |

### 设置OwnershipStrength策略

| 标签名称          | 父标签      | 子标签 | 参数标签 | 取值范围     | 使用说明                                                          |
| ----------------- | ----------- | ------ | -------- | ------------ | ----------------------------------------------------------------- |
| ownershipStrength | data_writer |        |          |              | 设置writer的ownershipStrength策略，仅在ownership为EXCLUSIVE时生效 |
|                   |             |        | value    | uint32内整数 | 值越大，优先级越高                                                |

### 设置Writer保活策略

DDS支持Endpoint级别的保活机制，不会真正触发发布/订阅端的配对数据变化，只是通知用户层状态变化，以便用户做出合适的处理。该保活机制主要在发布端（针对本地writer）和订阅端（针对远端writer）启动lease定时器，若发布端lease定时器超时后，会通知用户很久未发送数据，writer状态失活。

| 标签名称   | 父标签      | 子标签              | 参数标签 | 取值范围                                          | 使用说明                                                                                                                                                                                                                                  |
| ---------- | ----------- | ------------------- | -------- | ------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| liveliness | data_writer |                     |          |                                                   | 设置writer的保活策略                                                                                                                                                                                                                      |
|            |             | kind                |          | AUTOMATIC或MANUAL_BY_PARTICIPANT或MANUAL_BY_TOPIC | AUTOMATIC：DDS自动保活，无需用户关注；``MANUAL_BY_PARTICIPANT：只要participant中有writer活跃即所有writer均活跃；``MANUAL_BY_TOPIC：单个writer控制是否活跃，不予其他writer有联系。``MANUAL方式需要用户层发包或者周期调用保活来保持活跃状态 |
|            |             | lease_duration      |          |                                                   | 设置保活超时周期                                                                                                                                                                                                                          |
|            |             |                     | sec      | uint32内整数                                      |                                                                                                                                                                                                                                           |
|            |             |                     | nanosec  | uint32内整数                                      |                                                                                                                                                                                                                                           |
|            |             | announcement_period |          |                                                   | 设置announce报文发包周期，只在kind为AUTOMATIC时设置，建议小于``0.7*lease_duration                                                                                                                                                         |
|            |             |                     | sec      | uint32内整数                                      |                                                                                                                                                                                                                                           |
|            |             |                     | nanosec  | uint32内整数                                      |                                                                                                                                                                                                                                           |

### 设置Writer级别的propertyPolicy

| 标签名称         | 父标签      | 子标签     | 下级子标签 | 参数标签  | 取值范围                   | 使用说明                           |
| ---------------- | ----------- | ---------- | ---------- | --------- | -------------------------- | ---------------------------------- |
| propertiesPolicy | data_writer |            |            |           |                            |                                    |
|                  |             | properties |            |           |                            |                                    |
|                  |             |            | property   |           |                            | 设置具体属性策略，可配置多个该标签 |
|                  |             |            |            | name      | 属性名称，详细取值参见附录 |                                    |
|                  |             |            |            | value     | 属性取值，详细取值参见附录 |                                    |
|                  |             |            |            | propagate | false或true                |                                    |

### 设置数据多发

| **标签** | **父标签** | **子标签** | **取值范围** | **使用说明**      |
| -------------- | ---------------- | ---------------- | ------------------ | ----------------------- |
| sendMulti      | data_writer      |                  | bool               | 设置是否双发，缺省FALSE |

## DataReader

### 设置Reader History策略

| 标签名称   | 父标签      | 子标签 | 参数标签 | 取值范围            | 使用说明                |
| ---------- | ----------- | ------ | -------- | ------------------- | ----------------------- |
| historyQos | data_reader |        |          |                     | 设置reader的history策略 |
|            |             |        | kind     | KEEP_ALL或KEEP_LAST |                         |
|            |             |        | depth    | uint32范围内整数    |                         |

### 设置Reader资源限制策略

| 标签名称          | 父标签      | 子标签 | 参数标签                 | 取值范围    | 使用说明                                                                                                                                       |
| ----------------- | ----------- | ------ | ------------------------ | ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| resourceLimitsQos | data_reader |        |                          |             | 设置reader的资源限制策略 ``配置限制：1)<max_samples> >= <max_samples_per_instance>.``2)HistoryQos中 `<depth>` <= <max_samples_per_instance>. |
|                   |             |        | max_samples              | int32内整数 | 最大sample个数                                                                                                                                 |
|                   |             |        | max_instances            | int32内整数 | WITH_KEY的topic，最大instance个数                                                                                                              |
|                   |             |        | max_samples_per_instance | int32内整数 | 单instance最大sample个数                                                                                                                       |

### 设置Reader Durability策略

| 标签名称   | 父标签      | 子标签 | 参数标签 | 取值范围                  | 使用说明                   |
| ---------- | ----------- | ------ | -------- | ------------------------- | -------------------------- |
| durability | data_reader |        |          |                           | 设置reader的durability策略 |
|            |             |        | kind     | VOLATILE或TRANSIENT_LOCAL | 缺省值VOLATILE             |

### 设置Reader Reliability策略

| 标签名称    | 父标签      | 子标签 | 参数标签 | 取值范围              | 使用说明                   |
| ----------- | ----------- | ------ | -------- | --------------------- | -------------------------- |
| reliability | data_reader |        |          |                       | 设置reader的reliablity策略 |
|             |             |        | kind     | BEST_EFFORT或RELIABLE | 缺省值BEST_EFFORT          |

### 设置Reader Deadline策略

| 标签名称 | 父标签      | 子标签 | 参数标签 | 取值范围     | 使用说明                 |
| -------- | ----------- | ------ | -------- | ------------ | ------------------------ |
| deadline | data_reader |        |          |              | 设置reader的deadline策略 |
|          |             | period |          |              | 缺省无限                 |
|          |             |        | sec      | uint32内整数 |                          |
|          |             |        | nanosec  | uint32内整数 |                          |

### 设置Reader E2E策略

| 标签名称                | 父标签      | 子标签 | 参数标签 | 取值范围     | 使用说明                        |
| ----------------------- | ----------- | ------ | -------- | ------------ | ------------------------------- |
| e2e_protection          | data_reader |        |          | bool         | 设置reader的E2E开关             |
| e2e_p04_dataID          | data_reader |        |          | uint32内整数 | 设置reader的E2E dataID          |
| e2e_p04_minDataLength   | data_reader |        |          | uint16内整数 | 设置reader的E2E minDataLength   |
| e2e_p04_maxDataLength   | data_reader |        |          | uint16内整数 | 设置reader的E2E maxDataLength   |
| e2e_p04_maxDeltaCounter | data_reader |        |          | uint16内整数 | 设置reader的E2E maxDeltaCounter |

### 设置Reader LifeSpan策略

| 标签名称 | 父标签      | 子标签   | 参数标签 | 取值范围     | 使用说明                 |
| -------- | ----------- | -------- | -------- | ------------ | ------------------------ |
| lifespan | data_reader |          |          |              | 设置reader的lifespan策略 |
|          |             | duration |          |              | 缺省无限                 |
|          |             |          | sec      | uint32内整数 |                          |
|          |             |          | nanosec  | uint32内整数 |                          |

### 设置Reader Ownership策略

| 标签名称  | 父标签      | 子标签 | 参数标签 | 取值范围          | 使用说明                  |
| --------- | ----------- | ------ | -------- | ----------------- | ------------------------- |
| ownership | data_reader |        |          |                   | 设置reader的ownership策略 |
|           |             |        | kind     | SHARED或EXCLUSIVE | 缺省值SHARED              |

### 设置Reader级别的propertyPolicy

| 标签名称         | 父标签      | 子标签     | 下级子标签 | 参数标签  | 取值范围                   | 使用说明                           |
| ---------------- | ----------- | ---------- | ---------- | --------- | -------------------------- | ---------------------------------- |
| propertiesPolicy | data_reader |            |            |           |                            |                                    |
|                  |             | properties |            |           |                            |                                    |
|                  |             |            | property   |           |                            | 设置具体属性策略，可配置多个该标签 |
|                  |             |            |            | name      | 属性名称，详细取值参见附录 |                                    |
|                  |             |            |            | value     | 属性取值，详细取值参见附录 |                                    |
|                  |             |            |            | propagate | false或true                |                                    |

## DDS日志配置

| 标签名称                 | 父标签 | 子标签 | 下级子标签 | 参数标签 | 取值范围                             | 使用说明                                                             |
| ------------------------ | ------ | ------ | ---------- | -------- | ------------------------------------ | -------------------------------------------------------------------- |
| level                    | log    |        |            |          | Error                                | Warning                                                              |
| use_default              | log    |        |            |          | bool                                 | 默认true                                                             |
| consumer                 | log    |        |            |          |                                      | 定义要注册的消费者的类和配置，可以 通过这种方式注册多个消费者。      |
| latency_threshold        | log    |        |            |          | 纳秒值,不配的话默认是float_max       | 延时阈值，大于这个值会打印，业务可以自行设定，或者高时延包也会打印   |
| throughput_threshold     | log    |        |            |          | B/s不配的话默认是float_max,即不输出  | 吞吐，不配置不输出，配置后大于配置值输出（周期上报也会上报吞吐信息） |
| packetlossrate_threshold | log    |        |            |          | float 0~1 不配的话默认是0,即全部输出 | 丢包率，不配置全部输出，配置后大于配置值才输出                       |
| reportWithPktCount       | log    |        |            |          | uint                                 | 时延和吞吐打印也可以逐包或者间隔几个包打印一次                       |

典型配置示例：

```XML
<log>
    <!-- log level: Info,Warning,Error 需要重启生效-->
    <level>Warning|Event</level>
    <!--Clear consumers-->
    <use_default>FALSE</use_default>
    <!--终端console输出-->
    <consumer>
            <class>StdoutConsumer</class>
    </consumer>

    <!-- FileConsumer openning "a.log" in append mode
    可以配置多个FileConsumer，使用category_filter过滤器将不同模块log记录到不同文件
    -->
    <consumer> <!--第1个FileConsumer-->
            <class>FileConsumer</class>
            <property>
                    <name>filename</name>
                    <value>a.log</value> <!--可以指定路径,如/tmp/a.log-->
            </property>
            <property>
                    <name>append</name>
                    <value>TRUE</value>
            </property>
            <property>
                    <!-- max_file_size is in units of K bytes -->
                    <name>max_file_size</name>
                    <value>10240</value>
            </property>
            <property>
                    <name>category_filter</name>
                    <value>(CAT1)|(CAT2)|(CAT3)</value> <!--正则表达式如(RTPS_PDP)|(RTPS_EDP)-->
            </property>
    </consumer>
    <consumer> <!--第2个FileConsumer-->
            <class>FileConsumer</class>
            <property>
                    <name>filename</name>
                    <value>b.log</value> <!--可以指定路径,如/tmp/b.log-->
            </property>
            ......
    </consumer>
</log>
```

## RPC Service

profile_name作为server中的rpc_service查找名称

### 设置传输层配置

| 标签名称  | 父标签      | 子标签 | 参数标签 | 取值范围       | 使用说明                    |
| --------- | ----------- | ------ | -------- | -------------- | --------------------------- |
| transport | rpc_service |        |          | TCP/Local/RTPS | 配置底层传输协议，默认为TCP |

### 设置IP地址及端口号

| 标签名称 | 父标签      | 子标签 | 参数标签 | 取值范围             | 使用说明                                                      |
| -------- | ----------- | ------ | -------- | -------------------- | ------------------------------------------------------------- |
| ip       | rpc_service |        |          | 格式为127.0.0.1:7410 | 服务器的ip地址及端口号，transport配置为Local/RTPS时可以不配置 |

### 设置线程池大小

| 标签名称        | 父标签      | 子标签 | 参数标签 | 取值范围        | 使用说明             |
| --------------- | ----------- | ------ | -------- | --------------- | -------------------- |
| threadpool_size | rpc_service |        |          | uint32_t非0整数 | 服务端线程池线程数量 |

### 设置service名称

| 标签名称     | 父标签      | 子标签 | 参数标签 | 取值范围 | 使用说明                                                                                                                                                         |
| ------------ | ----------- | ------ | -------- | -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| service_name | rpc_service |        |          | 字符串   | 作为连接创建名称，不同名称创建不同连接，相同则复用同一连接，最好对应IDL文件名称进行区分。当前transport配置为Local时将创建/tmp/"service_name"的临时文件进行传输。 |

## RPC Server

profile_name为用户在调用接口创建server时传入的profilename。

### 设置绑定service名称

| 标签名称     | 父标签    | 子标签 | 参数标签 | 取值范围 | 使用说明                                                                                                      |
| ------------ | --------- | ------ | -------- | -------- | ------------------------------------------------------------------------------------------------------------- |
| service_name | rpc_sever |        |          | 字符串   | 用来查找此server绑定的rpc_service。多个server可以指定同一个rpc_service，表明这些server复用该service处理连接。 |

### 设置server名称

| 标签名称       | 父标签    | 子标签 | 参数标签 | 取值范围 | 使用说明                                                                                                                             |
| -------------- | --------- | ------ | -------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| interface_name | rpc_sever |        |          | 字符串   | 用于区分不同服务，需要匹配idl文件中interface_name。若存在module name则需将module与interface通过"_"拼接（modulename_interfacename）。 |

## RPC Service Proxy

profile_name作为client中的rpc_service_proxy查找名称。

### 设置RPC传输层配置

| 标签名称  | 父标签            | 子标签 | 参数标签 | 取值范围       | 使用说明                    |
| --------- | ----------------- | ------ | -------- | -------------- | --------------------------- |
| transport | rpc_service_proxy |        |          | TCP/Local/RTPS | 配置底层传输协议，默认为TCP |

### 设置server的IP地址及端口号

| 标签名称  | 父标签            | 子标签 | 参数标签 | 取值范围             | 使用说明                                                           |
| --------- | ----------------- | ------ | -------- | -------------------- | ------------------------------------------------------------------ |
| server_ip | rpc_service_proxy |        |          | 格式为127.0.0.1:7410 | 需要连接的服务端的IP地址及端口号。transport配置为Local时可不配置。 |

### 设置service proxy名称

| 标签名称   | 父标签            | 子标签 | 参数标签 | 取值范围 | 使用说明                                                                                                           |
| ---------- | ----------------- | ------ | -------- | -------- | ------------------------------------------------------------------------------------------------------------------ |
| proxy_name | rpc_service_proxy |        |          | 字符串   | 作为连接创建名称，不同名称创建不同连接，相同则复用同一连接。当前transport配置为Local时必须与service_name保持一致。 |

## RPC Client

profile_name为用户在调用接口创建client时传入的profilename。

### 设置绑定Client端service名称

| 标签名称          | 父标签     | 子标签 | 参数标签 | 取值范围 | 使用说明                                                                                                             |
| ----------------- | ---------- | ------ | -------- | -------- | -------------------------------------------------------------------------------------------------------------------- |
| rpc_service_proxy | rpc_client |        |          | 字符串   | 用来查找此client绑定的rpc_service_proxy。多个client可以指定同一个rpc_service_proxy，表明这些client将复用同一条连接。 |

### 设置Client端server名称

| 标签名称       | 父标签     | 子标签 | 参数标签 | 取值范围 | 使用说明                                                                                                                             |
| -------------- | ---------- | ------ | -------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| interface_name | rpc_client |        |          | 字符串   | 用于区分不同服务，需要匹配idl文件中interface_name。若存在module name则需将module与interface通过"_"拼接（modulename_interfacename）。 |

## RPC日志配置

| 标签名称 | 父标签  | 子标签 | 参数标签 | 取值范围                | 使用说明                         |
| -------- | ------- | ------ | -------- | ----------------------- | -------------------------------- |
| level    | rpc_log |        |          | None/Error/Warning/Info | log打印级别，默认不配置时为Error |

## 配置示例

### pub端示例

```XML
<?xml version='1.0' encoding='utf-8'?>
<dds>
    <profiles>
        <transport_descriptors>
            <transport_descriptor>
                <transport_id>TestTransport</transport_id>
                <type>UDPv4</type>
                <interfaceWhiteList>
                    <address>172.20.0.2</address>
                </interfaceWhiteList>
            </transport_descriptor>
        </transport_descriptors>
        <participant profile_name="pub_participant_profile">
            <domainId>0</domainId>
            <rtps>
                <useBuiltinTransports>false</useBuiltinTransports>
                <userTransports>
                    <transport_id>TestTransport</transport_id>
                </userTransports> 
            </rtps>
        </participant>
        <data_writer profile_name="WriterProfile" is_default_profile="true">
            <historyQos>
                <kind>KEEP_ALL</kind>
            </historyQos>
            <reliability>
                <kind>RELIABLE</kind>
            </reliability>
            <durability>
                <kind>TRANSIENT_LOCAL</kind>
            </durability>
        </data_writer>
        <topic profile_name="TopicProfile" is_default_profile="true">
        </topic>
    </profiles>
</dd
```

### sub端示例

```XML
<?xml version='1.0' encoding='utf-8'?>
<dds>
    <profiles>
        <transport_descriptors>
            <transport_descriptor>
                <transport_id>CpcoreInternalUdpTransport</transport_id>
                <type>UDPv4</type>
                <interfaceWhiteList>
                    <address>172.20.0.3</address>
                </interfaceWhiteList>
            </transport_descriptor>
        </transport_descriptors>
        <participant profile_name="sub_participant_profile">
            <domainId>0</domainId>
            <rtps>
                <useBuiltinTransports>false</useBuiltinTransports>
                <userTransports>
                    <transport_id>TestTransport</transport_id>
                </userTransports>
            </rtps>
        </participant>
        <data_reader profile_name="ReaderProfile" is_default_profile="true">
            <historyQos>
                <kind>KEEP_ALL</kind>
            </historyQos>
            <reliability>
                <kind>RELIABLE</kind>
            </reliability>
            <durability>
                <kind>TRANSIENT_LOCAL</kind>
            </durability>
        </data_reader>
        <topic profile_name="TopicProfile" is_default_profile="true">
        </topic>
    </profiles>
</dds>
```

### RPC Server示例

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

### RPC Client示例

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
