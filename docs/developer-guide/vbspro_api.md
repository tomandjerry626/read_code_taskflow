# VBSPro 接口文档

## 1. vbs::DataReader Class Reference

### 1.1. ∼DataReader()

```text
virtual vbs::DataReader::∼DataReader ( ) [virtual]

Destructor for the DataReader class.
```

**Note** :

```text
Thread-Safe: Yes
Lock-Free: Yes

This destructor cleans up and releases the resources held by the DataReader object. It safely deallocates the
memory assigned to the underlying reader implementation and the associated listener, setting their pointers
to nullptr to prevent dangling pointer access.
```

### 1.2. deserialize()

```text
bool vbs::DataReader::deserialize (
void∗payload_buffer,
const uint32_tpayload_len,
void∗data)

deserialize data from byte buffer to struct.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
payload_buffer byte buffer.
payload_len length of byte buffer.
data Pointer to the struct data
```

**Returns** :

```text
ReturnCode_t, true if success.
```

### 1.3. get_instance()

```text
vbs::DataReaderImpl∗vbs::DataReader::get_instance ( ) [inline]

Retrieve the instance of the DataReader.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No

This member function provides access to the internal DataReader instance represented by the reader_ptr_
member.
```

**Returns** :

```text
vbs::DataReader∗Pointer to the internal DataReader instance.
```

### 1.4. init_verify()

```text
bool vbs::DataReader::init_verify ( )

Check if initialization was successful.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No

This function verifies whether the previous initialization process completed successfully. It should be called
after the initialization routine to ensure that the system or object is ready for use.
```

**Returns** :

```text
true if the initialization was successful, false otherwise.
```

### 1.5. set_listener()[1/2]

```text
void vbs::DataReader::set_listener (
DataReaderListener∗constlistener)

set DataReaderListener.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
listener DataReaderListener mask StatusMask Default is StatusMask::all(), indicating all statuses.
```

### 1.6. set_listener()[2/2]

```text
void vbs::DataReader::set_listener (
DataReaderListener∗constlistener,
const vbs::StatusMask &mask)

set DataReaderListener.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
listener DataReaderListener
mask StatusMask
```

### 1.7. take()

```text
template<typename T , typename _NonConstEnabler = std::true_type>
ReturnCode_t vbs::DataReader::take (
LoanableCollection<T, _NonConstEnabler>∗datas,
SampleInfo∗infos) [inline]

take datas from reader if it has.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
datas vbs::LoanableCollectionImpl pointer. T is a type of reading data, data in it.
infos vbs::SampleInfo pointer. It has some infomation that whether the data valid and data's length.
```

**Returns** :

```text
vbs::ReturnCode_t, success is RETCODE_OK, failed is RETCODE_ERROR
```

### 1.8. take_buffer()

```text
template `<typename _NonConstEnabler = std::true_type>`
ReturnCode_t vbs::DataReader::take_buffer (
LoanableCollectionPtr<void∗, _NonConstEnabler>∗datas,
SampleInfo∗infos) [inline]

take datas from reader if it has.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
datas LoanableCollectionPtr pointer.
infos SampleInfo pointer. It has some infomation that whether the data valid and data's length.
```

**Returns** :

```text
ReturnCode_t, success is RETCODE_OK, failed is others
```

**Note** :

```text
only used for take dynamic type msg with medadata.
```

### 1.9. take_next_sample()[1/4]

```text
ReturnCode_t vbs::DataReader::take_next_sample (
vbs::VBSDynamicData∗data)

take next sample data.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
data void pointer.
```

**Returns** :

```text
vbs::ReturnCode_t, success is RETCODE_OK, failed is others
```

### 1.10 take_next_sample()[2/4]

```text
ReturnCode_t vbs::DataReader::take_next_sample (
vbs::VBSDynamicData∗data,
vbs::SampleInfo &info)

take next sample data.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
data VBSDynamicData pointer.
info VBSDynamicData SampleInfo.
```

**Returns** :

```text
vbs::ReturnCode_t, success is RETCODE_OK, failed is others
```

### 1.11 take_next_sample()[3/4]

```text
ReturnCode_t vbs::DataReader::take_next_sample (
void∗data)

take next sample data.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
data void pointer.
```

**Returns** :

```text
vbs::ReturnCode_t, success is RETCODE_OK, failed is others
```

### 1.12 take_next_sample()[4/4]

```text
ReturnCode_t vbs::DataReader::take_next_sample (
void∗data,
vbs::SampleInfo &info)

take next sample data.
```

**Note** :

```text
- Thread-Safe: Yes
```

**Parameters** :

```text
data void pointer.
info VBSDynamicData SampleInfo.
```

**Returns** :

```text
vbs::ReturnCode_t, success is RETCODE_OK, failed is others
```

## 2. vbs::DataReaderListener Class Reference

### 2.1. on_data_available()

```text
virtual void vbs::DataReaderListener::on_data_available (
DataReader∗constreader) [virtual]

This method is called when the Subscriber read the data.
```

**Parameters** :

```text
reader Pointer to the associated Subscriber
```

### 2.2. on_e2e_exception()

```text
virtual void vbs::DataReaderListener::on_e2e_exception (
const E2EExceptionStatus &status) [virtual]

A method called when on_e2e_exception
```

**Parameters** :

```text
status on_e2e_exception
```

### 2.3. on_endpoint_crash()

```text
virtual void vbs::DataReaderListener::on_endpoint_crash (
DataReader∗constreader,
const vbs::EndpointCrashStatus &status) [virtual]

A method called when a endpoint is crashed
```

**Parameters** :

```text
reader Pointer to the associated Publisher
status The endpoint crash status
```

### 2.4. on_liveliness_changed()

```text
virtual void vbs::DataReaderListener::on_liveliness_changed (
DataReader∗constreader,
const vbs::LivelinessChangedStatus &status) [virtual]

Method called when the liveliness status associated to a subscriber changes.
```

**Parameters** :

```text
reader The DataReader
status The liveliness changed status
```

### 2.5. on_requested_deadline_missed()

```text
virtual void vbs::DataReaderListener::on_requested_deadline_missed (
DataReader∗constreader,
const vbs::RequestedDeadlineMissedStatus &status) [virtual]

Virtual method to be called when a topic misses the deadline period
```

**Parameters** :

```text
reader DataReader
status The requested deadline missed status
```

### 2.6. on_sample_lost()

```text
virtual void vbs::DataReaderListener::on_sample_lost (
DataReader∗constreader,
const vbs::SampleLostStatus &status) [virtual]

Method called when a sample was lost.
```

**Parameters** :

```text
reader The DataReader
status The sample lost status
```

### 2.7. on_subscription_matched()

```text
virtual void vbs::DataReaderListener::on_subscription_matched (
DataReader∗constreader,
const vbs::SubscriptionMatchedStatus &info) [virtual]

This method is called when the c is matched (or unmatched) against an endpoint.
```

**Parameters** :

```text
reader Pointer to the associated Subscriber
info Information regarding the matched publisher
```

## 3. vbs::DataWriter Class Reference

### 3.1. assert_liveliness()

```text
bool vbs::DataWriter::assert_liveliness ( )

This operation manually asserts the liveliness of the DataWriter. This is used in combination with the Liveliness←↩
QosPolicy to indicate to the Service that the entity remains active. This operation need only be used if the LIVEL←↩
INESS setting is either MANUAL_BY_PARTICIPANT or MANUAL_BY_TOPIC. Otherwise, it has no effect.
```

**Note** :

```text
Writing data via the write operation on a DataWriter asserts liveliness on the DataWriter itself and its
DomainParticipant. Consequently the use of assert_liveliness is only needed if the application is not writ-
ing data regularly.
```

**Returns** :

```text
True if asserted, false otherwise
```

### 3.2. discard_loan()

```text
bool vbs::DataWriter::discard_loan (
void∗&sample)

Discards a loaned sample pointer.

See the description on loan_sample for how and when to call this method.
```

**Parameters** :

```text
in,out sample Pointer to the previously loaned sample.
```

**Returns** :

```text
True if correct, false otherwise
```

### 3.3. get_instance()

```text
vbs::DataWriterImpl∗vbs::DataWriter::get_instance ( ) [inline]

Retrieve the instance of the DataWriter.
```

**Note** :

```text
Thread-Safe: Yes
This member function provides access to the internal DataWriter instance represented by the writer_ptr_
member.
```

**Returns** :

```text
vbs::DataWriter∗Pointer to the internal DataWriter instance.
```

### 3.4. init_verify()

```text
bool vbs::DataWriter::init_verify ( )

Check if initialization was successful.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No

This function verifies whether the previous initialization process completed successfully. It should be called
after the initialization routine to ensure that the system or object is ready for use.
```

**Returns** :

```text
true if the initialization was successful, false otherwise.
```

### 3.5. loan_sample()[1/2]

```text
bool vbs::DataWriter::loan_sample (
void∗&sample)

Get a pointer to the internal pool where the user could directly write.

This method can only be used on a DataWriter for a text data type. It will provide the user with a pointer to an
internal buffer where the data type can be prepared for sending.

Once the sample has been prepared, it can then be published by calling write. After a successful call to write, the
middleware takes ownership of the loaned pointer again, and the user should not access that memory again.

If, for whatever reason, the sample is not published, the loan can be returned by calling discard_loan.
```

**Parameters** :

```text
out sample Pointer to the sample on the internal pool.
```

**Returns** :

```text
True if correct, false otherwise
```

### 3.6. loan_sample()[2/2]

```text
bool vbs::DataWriter::loan_sample (
void∗&sample,
uint32_tsize)

Get a pointer to the internal pool where the user could directly write.

This method can be used on a DataWriter for a data type which is not text(if size is not zero). It will provide the
user with a pointer to an internal buffer where the data type can be prepared for sending.

Once the sample has been prepared, it can then be published by calling write. After a successful call to write, the
middleware takes ownership of the loaned pointer again, and the user should not access that memory again.

If, for whatever reason, the sample is not published, the loan can be returned by calling discard_loan.
```

**Parameters** :

```text
out sample Pointer to the sample on the internal pool.

in size size of sample, if equals 0, use type`size
```

**Returns** :

```text
True if correct, false otherwise
```

### 3.7. serialize()

```text
bool vbs::DataWriter::serialize (
void∗constdata,
void∗constdest_buffer,
uint32_t∗constdest_len)

serialize data to raw buffer.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
data [IN] user data to be serialized.
dest_buffer [IN/OUT] the pointer to serialized data.
dest_len [IN/OUT] input the max length of payload buffer, output length of serialized data.
```

**Returns** :

```text
True if correct, false otherwise
```

### 3.8. set_listener()[1/2]

```text
void vbs::DataWriter::set_listener (
DataWriterListener∗constlistener)

set DataWriterListener.
```

**Note** :

```text
Thread-Safe: Yes
Lock-Free: Yes
```

**Parameters** :

```text
listener DataWriterListener mask StatusMask Default is StatusMask::all(), indicating all statuses.
```

### 3.9. set_listener()[2/2]

```text
void vbs::DataWriter::set_listener (
DataWriterListener∗constlistener,
const vbs::StatusMask &mask)

set DataWriterListener.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

**Parameters** :

```text
listener DataWriterListener
mask StatusMask
```

### 3.10 write()[1/3]

```text
bool vbs::DataWriter::write (
const VBSDynamicData∗data)

Write dynamic type data.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
data data
```

**Returns** :

```text
True if correct, false otherwise
```

**Note** :

```text
only used for dynamic type data.
```

### 3.11 write()[2/3]

```text
template `<typename T>`
bool vbs::DataWriter::write (
T∗constdata) [inline]

Write data to the topic.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
data Pointer to the data
```

**Returns** :

```text
True if correct, false otherwise
```

### 3.12 write()[3/3]

```text
bool vbs::DataWriter::write (
VBSDynamicData∗data)

Write dynamic type data.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
data data
```

**Returns** :

```text
True if correct, false otherwise
```

**Note** :

```text
only used for dynamic type data.
```

### 3.13 write_buffer()

```text
bool vbs::DataWriter::write_buffer (
void∗constdata,
const uint32_t &len)

Write data to the topic.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
data serialized data or no-deserialized data.
len length of data.
```

**Returns** :

```text
True if correct, false otherwise
```

## 4. vbs::DataWriterListener Class Reference

### 4.1. on_endpoint_crash()

```text
virtual void vbs::DataWriterListener::on_endpoint_crash (
DataWriter∗constwriter,
const vbs::EndpointCrashStatus &status) [virtual]

A method called when a endpoint is crashed
```

**Parameters** :

```text
writer Pointer to the associated DataWriter
status The endpoint crash status
```

### 4.2. on_liveliness_lost()

```text
virtual void vbs::DataWriterListener::on_liveliness_lost (
DataWriter∗constwriter,
const vbs::LivelinessLostStatus &status) [virtual]

Method called when the liveliness of a publisher is lost.
```

**Parameters** :

```text
writer The publisher
status The liveliness lost status
```

### 4.3. on_offered_deadline_missed()

```text
virtual void vbs::DataWriterListener::on_offered_deadline_missed (
DataWriter∗constwriter,
const vbs::OfferedDeadlineMissedStatus &status) [virtual]

A method called when a deadline is missed
```

**Parameters** :

```text
writer Pointer to the associated Publisher
status The deadline missed status
```

### 4.4. on_publication_matched()

```text
virtual void vbs::DataWriterListener::on_publication_matched (
DataWriter∗constwriter,
const vbs::PublicationMatchedStatus &info) [virtual]

This method is called when the Publisher is matched (or unmatched) against an endpoint.
```

**Parameters** :

```text
writer Pointer to the associated Publisher
info Information regarding the matched subscriber
```

## 5. vbs::DomainParticipant Class Reference

### 5.1. ∼DomainParticipant()

```text
virtual vbs::DomainParticipant::∼DomainParticipant ( ) [virtual]

Participant deconstructor.
```

**Note** :

```text
Thread-Safe: Yes
Lock-Free: Yes
```

### 5.2. add_topic()[1/2]

```text
void vbs::DomainParticipant::add_topic (
const std::string &topic_name,
const std::string &topic_type,
Topic∗topic_ptr)

Add a DomainParticipant∗, topicname , topictypetopic∗and Topic∗in map.
```

**Note** :

```text
Thread-Safe: Yes
len(topic_name) != 0 && len(topic_type) != 0
```

**Parameters** :

```text
topic_name Name of the topic to be created.
topic_type Name of the data type for the topic.
topic_ptr
```

### 5.3. add_topic()[2/2]

```text
void vbs::DomainParticipant::add_topic (
ContentFilteredTopic∗topic_ptr)

Add a ContentFilteredTopic in set.
```

**Note** :

```text
Thread-Safe: Yes
len(topic_name) != 0 && len(topic_type) != 0
```

**Parameters** :

```text
topic_ptr A pointer to a ContentFilteredTopic object that defines the topic and its content filter rules. The
caller must ensure that this pointer is valid for the duration of its use.
```

### 5.4. create_contentfilteredtopic()

```text
ContentFilteredTopic∗vbs::DomainParticipant::create_contentfilteredtopic (
const std::string &name,
Topic∗related_topic,
const std::string &filter_expression,
const std::vector[std::string](std::string)&expression_parameters )

Creates a contentfilteredtopic with a given name and related_topic.
```

**Note** :

```text
Thread-Safe: Yes
len(name) != 0 && related_topic != nullptr
```

**Parameters** :

```text
name The name of the contentfilteredtopic to be created.
related_topic The related_topic of the created topic.
filter_expression The filter_expression is the rules to filter
expression_parameters The expression_parameters is the content to filter
```

**Returns** :

```text
Pointer to the created ContentfilteredTopic. If the creation fails or any other error occurs, nullptr is returned.
```

### 5.5. create_data_reader()[1/8]

```text
DataReader∗vbs::DomainParticipant::create_data_reader (
ContentFilteredTopic∗constlocal_topic,
const DataReaderQos & reader_qos,
DataReaderListener∗constlistener)

Creates and returns a pointer to a new DataReader instance.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
len(profile_name) != 0
listener != nullptr
```

**Parameters** :

```text
local_topic Topic on which data will be subscribed to.
reader_qos Qos for the DataReader.
listener Pointer to the listener for the DataReader. mask Status mask for the DataReader; default is all
Generated by Doxygen** statuses.
```

**Returns** :

```text
Pointer to the newly created DataReader. If the creation fails or any other error occurs, nullptr is returned.
```

### 5.6. create_data_reader()[2/8]

```text
DataReader∗vbs::DomainParticipant::create_data_reader (
ContentFilteredTopic∗constlocal_topic,
const DataReaderQos & reader_qos,
DataReaderListener∗constlistener,
const StatusMask &mask)

Creates and returns a pointer to a new DataReader instance.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
len(profile_name) != 0
listener != nullptr
```

**Parameters** :

```text
local_topic Topic on which data will be subscribed to.
reader_qos Qos for the DataReader.
listener Pointer to the listener for the DataReader.
mask Status mask for the DataReader; default is all statuses.
```

**Returns** :

```text
Pointer to the newly created DataReader. If the creation fails or any other error occurs, nullptr is returned.
```

### 5.7. create_data_reader()[3/8]

```text
DataReader∗vbs::DomainParticipant::create_data_reader (
ContentFilteredTopic∗constlocal_topic,
const std::string &profile_name,
DataReaderListener∗constlistener)

Creates and returns a pointer to a new DataReader instance.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
len(profile_name) != 0
listener != nullptr
```

**Parameters** :

```text
local_topic Topic on which data will be subscribed to.
profile_name Configuration profile name for the DataReader.
listener Pointer to the listener for the DataReader. mask Status mask for the DataReader; default is all
statuses.
```

**Returns** :

```text
Pointer to the newly created DataReader. If the creation fails or any other error occurs, nullptr is returned.
```

### 5.8. create_data_reader()[4/8]

```text
DataReader∗vbs::DomainParticipant::create_data_reader (
ContentFilteredTopic∗constlocal_topic,
const std::string &profile_name,
DataReaderListener∗constlistener,
const StatusMask &mask)

Creates and returns a pointer to a new DataReader instance.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
len(profile_name) != 0
listener != nullptr
```

**Parameters** :

```text
local_topic Topic on which data will be subscribed to.
profile_name Configuration profile name for the DataReader.
listener Pointer to the listener for the DataReader.
mask Status mask for the DataReader; default is all statuses.
```

**Returns** :

```text
Pointer to the newly created DataReader. If the creation fails or any other error occurs, nullptr is returned.
```

### 5.9. create_data_reader()[5/8]

```text
DataReader∗vbs::DomainParticipant::create_data_reader (
Topic∗constlocal_topic,
const DataReaderQos & reader_qos,
DataReaderListener∗constlistener)
Creates and returns a pointer to a new DataReader instance.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
len(profile_name) != 0
listener != nullptr
```

**Parameters** :

```text
local_topic Topic on which data will be subscribed to.
reader_qos Qos for the DataReader.
listener Pointer to the listener for the DataReader. mask Status mask for the DataReader; default is all
statuses.
```

**Returns** :

```text
Pointer to the newly created DataReader. If the creation fails or any other error occurs, nullptr is returned.
```

### 5.10 create_data_reader()[6/8]

```text
DataReader∗vbs::DomainParticipant::create_data_reader (
Topic∗constlocal_topic,
const DataReaderQos & reader_qos,
DataReaderListener∗constlistener,
const StatusMask &mask)

Creates and returns a pointer to a new DataReader instance.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
len(profile_name) != 0
listener != nullptr
```

**Parameters** :

```text
local_topic Topic on which data will be subscribed to.
reader_qos Qos for the DataReader.
listener Pointer to the listener for the DataReader.
mask Status mask for the DataReader; default is all statuses.
```

**Returns** :

```text
Pointer to the newly created DataReader. If the creation fails or any other error occurs, nullptr is returned.
```

### 5.11 create_data_reader()[7/8]

```text
DataReader∗vbs::DomainParticipant::create_data_reader (
Topic∗constlocal_topic,
const std::string &profile_name,
DataReaderListener∗constlistener)

Creates and returns a pointer to a new DataReader instance.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
len(profile_name) != 0
listener != nullptr
```

**Parameters** :

```text
local_topic Topic on which data will be subscribed to.
profile_name Configuration profile name for the DataReader.
listener Pointer to the listener for the DataReader. mask Status mask for the DataReader; default is all
statuses.
```

**Returns** :

```text
Pointer to the newly created DataReader. If the creation fails or any other error occurs, nullptr is returned.
```

### 5.12 create_data_reader()[8/8]

```text
DataReader∗vbs::DomainParticipant::create_data_reader (
Topic∗constlocal_topic,
const std::string &profile_name,
DataReaderListener∗constlistener,
const StatusMask &mask)

Creates and returns a pointer to a new DataReader instance.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
len(profile_name) != 0
listener != nullptr
```

**Parameters** :

```text
local_topic Topic on which data will be subscribed to.
profile_name Configuration profile name for the DataReader.
listener Pointer to the listener for the DataReader.
mask Status mask for the DataReader; default is all statuses.
```

**Returns** :

```text
Pointer to the newly created DataReader. If the creation fails or any other error occurs, nullptr is returned.
```

### 5.13 create_data_writer()[1/4]

```text
DataWriter∗vbs::DomainParticipant::create_data_writer (
Topic∗constlocal_topic,
const DataWriterQos & writer_qos,
DataWriterListener∗constlistener,
const StatusMask &mask)

Creates and returns a pointer to a new DataWriter instance.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
len(profile_name) != 0
```

**Parameters** :

```text
local_topic Topic on which data will be published.
writer_qos Qos for the DataWriter.
listener Pointer to the listener for the DataWriter; default is nullptr.
mask Status mask for the DataWriter; default is all statuses.
```

**Returns** :

```text
Pointer to the newly created DataWriter. If the creation fails or any other error occurs, nullptr is returned.
```

### 5.14 create_data_writer()[2/4]

```text
DataWriter∗vbs::DomainParticipant::create_data_writer (
Topic∗constlocal_topic,
const DataWriterQos & writer_qos,
DataWriterListener∗constlistener = nullptr)

Creates and returns a pointer to a new DataWriter instance.
```

**Note** :

```text
Thread-Safe: Yes
Lock-Free: Yes
len(profile_name) != 0
```

**Parameters** :

```text
local_topic Topic on which data will be published.
writer_qos Qos for the DataWriter.
listener Pointer to the listener for the DataWriter; default is nullptr. mask Status mask for the DataWriter;
default is all statuses.
```

**Returns** :

```text
Pointer to the newly created DataWriter. If the creation fails or any other error occurs, nullptr is returned.
```

### 5.15 create_data_writer()[3/4]

```text
DataWriter∗vbs::DomainParticipant::create_data_writer (
Topic∗constlocal_topic,
const std::string &profile_name,
DataWriterListener∗constlistener,
const StatusMask &mask)

Creates and returns a pointer to a new DataWriter instance.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
len(profile_name) != 0
```

**Parameters** :

```text
local_topic Topic on which data will be published.
profile_name Configuration profile name for the DataWriter.
listener Pointer to the listener for the DataWriter; default is nullptr.
mask Status mask for the DataWriter; default is all statuses.
```

**Returns** :

```text
Pointer to the newly created DataWriter. If the creation fails or any other error occurs, nullptr is returned.
```

### 5.16 create_data_writer()[4/4]

```text
DataWriter∗vbs::DomainParticipant::create_data_writer (
Topic∗constlocal_topic,
const std::string &profile_name,
DataWriterListener∗constlistener = nullptr)

Creates and returns a pointer to a new DataWriter instance.
```

**Note** :

```text
Thread-Safe: Yes
Lock-Free: Yes
len(profile_name) != 0
```

**Parameters** :

```text
local_topic Topic on which data will be published.
profile_name Configuration profile name for the DataWriter.
listener Pointer to the listener for the DataWriter; default is nullptr. mask Status mask for the
DataWriter; default is all statuses.
```

**Returns** :

```text
Pointer to the newly created DataWriter. If the creation fails or any other error occurs, nullptr is returned.
```

### 5.17 create_dynamic_type_topic()

```text
Topic∗vbs::DomainParticipant::create_dynamic_type_topic (
const std::string &topic_name,
const std::string &type_name,
VBSDynamicType &dyn_type,
const std::string &profile_name = "")

Creates a topic with a given name and dynamic type.
```

**Note** :

```text
Thread-Safe: Yes
len(topic_name) != 0 && len(type_name) != 0 && len(profile_name) != 0
```

**Parameters** :

```text
topic_name Name of the topic to be created.
type_name Name of the data type for the topic.
dyn_type Pointer to the DynamicType representing the data type.
profile_name Name of the QoS profile for the topic.
```

**Returns** :

```text
Pointer to the created Topic. If the creation fails or any other error occurs, nullptr is returned.
```

### 5.18 create_topic()[1/4]

```text
Topic∗vbs::DomainParticipant::create_topic (
const std::string &topic_name,
const std::string &type_name,
TypeSupport const &local_type,
const std::string &profile_name = "")

Creates a topic with a given name and type.
```

**Note** :

```text
Thread-Safe: Yes
len(topic_name) != 0 && len(type_name) != 0 && len(profile_name) != 0
```

**Parameters** :

```text
topic_name Name of the topic to be created.
type_name Name of the data type for the topic.
local_type TypeSupport object representing the data type.
profile_name Name of the QoS profile for the topic.
```

**Returns** :

```text
Pointer to the created Topic. If the creation fails or any other error occurs, nullptr is returned.
```

### 5.19 create_topic()[2/4]

```text
Topic∗vbs::DomainParticipant::create_topic (
const std::string &topic_name,
const std::string &type_name,
TypeSupport const &local_type,
const TopicQos &topic_qos)

Creates a topic with a given name and type.
```

**Note** :

```text
Thread-Safe: Yes
len(topic_name) != 0 && len(type_name) != 0 && len(profile_name) != 0
```

**Parameters** :

```text
topic_name Name of the topic to be created.
type_name Name of the data type for the topic.
local_type TypeSupport object representing the data type.
topic_qos Qos for the Topic.
```

**Returns** :

```text
Pointer to the created Topic. If the creation fails or any other error occurs, nullptr is returned.
```

### 5.20 create_topic()[3/4]

```text
Topic∗vbs::DomainParticipant::create_topic (
const std::string &topic_name,
TypeSupport const &local_type,
const std::string &profile_name = "")

Creates a topic with a given name and type.
```

**Note** :

```text
Thread-Safe: Yes
len(topic_name) != 0 && len(profile_name) != 0
```

**Parameters** :

```text
topic_name Name of the topic to be created.
local_type TypeSupport object representing the data type.
profile_name Name of the QoS profile for the topic.
```

**Returns** :

```text
Pointer to the created Topic. If the creation fails or any other error occurs, nullptr is returned.
```

### 5.21 create_topic()[4/4]

```text
Topic∗vbs::DomainParticipant::create_topic (
const std::string &topic_name,
TypeSupport const &local_type,
const TopicQos &topic_qos)

Creates a topic with a given name and type.
```

**Note** :

```text
Thread-Safe: Yes
len(topic_name) != 0 && len(profile_name) != 0
```

**Parameters** :

```text
topic_name Name of the topic to be created.
local_type TypeSupport object representing the data type.
topic_qos Qos for the Topic.
```

**Returns** :

```text
Pointer to the created Topic. If the creation fails or any other error occurs, nullptr is returned.
```

### 5.22 del_content_filtered_topics()

```text
void vbs::DomainParticipant::del_content_filtered_topics ( )

clear the set.
```

**Note** :

```text
Thread-Safe: Yes
```

### 5.23 del_participant_infos()

```text
void vbs::DomainParticipant::del_participant_infos ( )

clear the map.
```

**Note** :

```text
Thread-Safe: Yes
```

### 5.24 delete_data_reader()

```text
ReturnCode_t vbs::DomainParticipant::delete_data_reader (
const DataReader∗reader)

Deletes a given DataReader.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

**Parameters** :

```text
reader Pointer to the DataReader to be deleted.
```

**Returns** :

```text
Return code indicating success or failure of the operation.
```

### 5.25 delete_data_writer()

```text
ReturnCode_t vbs::DomainParticipant::delete_data_writer (
const DataWriter∗writer)

Deletes a given DataWriter instance.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

**Parameters** :

```text
writer Pointer to the DataWriter to delete.
```

**Returns** :

```text
Return code indicating the result of the deletion.
```

### 5.26 delete_topic()[1/2]

```text
ReturnCode_t vbs::DomainParticipant::delete_topic (
const Topic∗topic)

Deletes a given topic.
```

**Note** :

```text
Thread-Safe: Yes
topic != nullptr
```

**Parameters** :

```text
topic Pointer to the Topic to be deleted.
```

**Returns** :

```text
Return code indicating success or failure of the operation.
```

### 5.27 delete_topic()[2/2]

```text
ReturnCode_t vbs::DomainParticipant::delete_topic (
ContentFilteredTopic∗topic)

Deletes a given topic.
```

**Note** :

```text
Thread-Safe: Yes
topic != nullptr
```

**Parameters** :

```text
topic Pointer to the Topic to be deleted.
```

**Returns** :

```text
Return code indicating success or failure of the operation.
```

### 5.28 delete_xml_instance()

```text
static void vbs::DomainParticipant::delete_xml_instance ( ) [static]

delete all xml info
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

### 5.29 find_topic()

```text
Topic∗vbs::DomainParticipant::find_topic (
const std::string &topic_name,
const std::string &topic_type)

Find a topic∗by DomainParticipant∗, topicname and topictype.
```

**Note** :

```text
Thread-Safe: Yes
len(topic_name) != 0 && len(topic_type) != 0
```

**Parameters** :

```text
topic_name Name of the topic to be created.
topic_type Name of the data type for the topic.
```

**Returns** :

```text
topic_ptr.
```

### 5.30 get_domain_id()

```text
DomainId_t vbs::DomainParticipant::get_domain_id ( )

get domain id
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

**Returns** :

```text
domain_id
```

### 5.31 get_dynamic_type()

```text
VBSDynamicType vbs::DomainParticipant::get_dynamic_type (
const std::string &type_name)

Get dynamic_type.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
len(topic_name) != 0
```

**Parameters** :

```text
type_name Data type name bound to given Topics
```

**Returns** :

```text
DynamicType_Ptr instance describe Data type struct info
```

### 5.32 get_instance()

```text
vbs::DomainParticipantImpl∗vbs::DomainParticipant::get_instance ( )

Gets the instance of the DomainParticipant.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

**Returns** :

```text
Pointer to the DomainParticipant instance.
```

### 5.33 init_verify()

```text
bool vbs::DomainParticipant::init_verify ( )

Check if initialization was successful.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
This function verifies whether the previous initialization process completed successfully. It should be called
after the initialization routine to ensure that the system or object is ready for use.
```

**Returns** :

```text
true if the initialization was successful, false otherwise.
```

### 5.34 register_remote_topic()[1/2]

```text
void vbs::DomainParticipant::register_remote_topic ( )

register remote topic name
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

### 5.35 register_remote_topic()[2/2]

```text
void vbs::DomainParticipant::register_remote_topic (
const std::string &topic_name)

register_remote_topic
```

**Note** :

```text
len(topic_name) != 0
Thread-Safe: No
Lock-Free: No
```

**Parameters** :

```text
topic_name Name of the remote topic to be registered.
```

### 5.36 remove_topic()

```text
void vbs::DomainParticipant::remove_topic (
const Topic∗topic_ptr)

Remove a piece of data by topic∗.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
topic_ptr Topic pointer.
```

### 5.37 set_listener()

```text
void vbs::DomainParticipant::set_listener (
DomainParticipantListener∗listener)

set listener
```

**Note** :

```text
Thread-Safe: Yes
listener != nullptr
```

**Parameters** :

```text
listener DomainParticipantListener
```

### 5.38 unregister_remote_topic()

```text
void vbs::DomainParticipant::unregister_remote_topic ( )

unregister remote topic name
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

## 6. vbs::DomainParticipantFactory Class Reference

### 6.1. create_participant()[1/3]

```text
::vbs::DomainParticipant∗vbs::DomainParticipantFactory::create_participant (
const DomainId_t &did,
const DomainParticipantQos &domain_participant_qos,
DomainParticipantListener∗listener = nullptr) [static]

Create a DomainParticipant using qos.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
This static function initializes and returns a DomainParticipant by using a qos object as input.
```

**Parameters** :

```text
did Domain id.
domain_participant_qos DomainParticipant qos object.
listener Pointer to the associated DomainParticipantListener. Default is nullptr, indicating no
listener.
```

**Returns** :

```text
vbs::DomainParticipant∗Pointer to the newly created DomainParticipant. If the creation fails or any other error
occurs, nullptr is returned.
```

### 6.2. create_participant()[2/3]

```text
::vbs::DomainParticipant∗vbs::DomainParticipantFactory::create_participant (
const DomainId_t &did,
const std::string &xml_file_name,
const std::string &profile_name,
DomainParticipantListener∗listener = nullptr) [static]

Create a DomainParticipant using specified XML file and profile name.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
This static function initializes and returns a DomainParticipant by taking an XML configuration file name and a
profile name as input.
```

**Parameters** :

```text
did Domain id.
xml_file_name The name of the XML configuration file used for initializing the DomainParticipant.
```

**Note** :

```text
len(xml_file_name) != 0 && len(xml_file_name)<= 255
```

**Parameters** :

```text
profile_name The name of the profile within the XML configuration file to be applied.
```

**Note** :

```text
len(profile_name) != 0
```

**Parameters** :

```text
listener Pointer to the associated DomainParticipantListener. Default is nullptr, indicating no listener.
```

**Returns** :

```text
vbs::DomainParticipant∗Pointer to the newly created DomainParticipant. If the creation fails or any other error
occurs, nullptr is returned.
```

### 6.3. create_participant()[3/3]

```text
::vbs::DomainParticipant∗vbs::DomainParticipantFactory::create_participant (
const std::string &xml_file_name,
const std::string &profile_name,
DomainParticipantListener∗listener = nullptr) [static]

Create a DomainParticipant using specified XML file and profile name.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
This static function initializes and returns a DomainParticipant by taking an XML configuration file name and a
profile name as input.
```

**Parameters** :

```text
xml_file_name The name of the XML configuration file used for initializing the DomainParticipant.
```

**Note** :

```text
len(xml_file_name) != 0 && len(xml_file_name)<= 255
```

**Parameters** :

```text
profile_name The name of the profile within the XML configuration file to be applied.
```

**Note** :

```text
len(profile_name) != 0
```

**Parameters** :

```text
listener Pointer to the associated DomainParticipantListener. Default is nullptr, indicating no listener.
```

**Returns** :

```text
vbs::DomainParticipant∗Pointer to the newly created DomainParticipant. If the creation fails or any other error
occurs, nullptr is returned.
```

### 6.4. get_vbs_api_version()

```text
static std::string vbs::DomainParticipantFactory::get_vbs_api_version ( ) [inline], [static]

This static function get vbs api version
```

**Note** :

```text
Thread-Safe: Yes
Lock-Free: Yes
```

**Returns** :

```text
vbs api version
```

### 6.5. get_vbs_version()

```text
static std::string vbs::DomainParticipantFactory::get_vbs_version (
VbsVersionModulevbs_module = VbsVersionModule::FWK) [static]

This static function get vbs version
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
vbs_module FWK or EVBS or DSF
```

**Returns** :

```text
vbs version
```

## 7. vbs::Topic Class Reference

### 7.1. ∼Topic()

```text
virtual vbs::Topic::∼Topic ( ) [virtual]

Topic constructor.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

### 7.2. create_data()

```text
VBSDynamicData∗vbs::Topic::create_data ( )

create DynamicData data.
```

**Note** :

```text
Thread-Safe: Yes
```

**Returns** :

```text
DynamicData∗if correct, nullptr otherwise
```

### 7.3. delete_data()

```text
ReturnCode_t vbs::Topic::delete_data (
VBSDynamicData∗data)

delete DynamicData data.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
data pointer to the DynamicData
```

**Returns** :

```text
DynamicData∗if correct, nullptr otherwise
```

### 7.4. get_instance()

```text
vbs::TopicImpl∗vbs::Topic::get_instance ( ) [inline]

Retrieve the instance of the topic.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
This member function provides access to the internal topic instance represented by the topic_ptr_ member.
```

**Returns** :

```text
vbs::Topic∗Pointer to the internal topic instance.
```

### 7.5. get_topic_name()

```text
std::string vbs::Topic::get_topic_name ( ) const

get topic name
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

**Returns** :

```text
topic name
```

### 7.6. get_topic_throughput()

```text
bool vbs::Topic::get_topic_throughput (
NetTrafficInfo(&)info[2],
intinterval = 10)

Get Topic VBS throughput in the given time, this function will block.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

**Parameters** :

```text
info NetTrafficInfo array, info[0] is send traffic info, info[1] is recv traffic info.
interval Interval for collecting throughput.
```

**Returns** :

```text
True on success.
```

### 7.7. init_verify()

```text
bool vbs::Topic::init_verify ( )

Check if initialization was successful.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
This function verifies whether the previous initialization process completed successfully. It should be called
after the initialization routine to ensure that the system or object is ready for use.
```

**Returns** :

```text
true if the initialization was successful, false otherwise.
```

### 7.8. to_string()[1/2]

```text
static std::string vbs::Topic::to_string (
const VBSDynamicData∗data,
intenum_mode = 0) [static]

print DynamicData to string in json format
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
data DynamicData ptr
enum_mode enum type print mode

If enum_mode is 0, it can print like TK_NONE. If enum_mode is 1, it can print true value, like 0. If enum_mode is 2,
it can print true value and name, like TK_NONE(0).
```

**Returns** :

```text
data content string with json format
```

### 7.9. to_string()[2/2]

```text
static std::ostream& vbs::Topic::to_string (
std::ostream &out,
const VBSDynamicData∗data,
intenum_mode = 0) [static]

print DynamicData to ostream
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

**Parameters** :

```text
out ostream object
data DynamicData ptr
enum_mode enum type print mode

If enum_mode is 0, it can print like TK_NONE. If enum_mode is 1, it can print true value, like 0. If enum_mode is 2,
it can print true value and name, like TK_NONE(0).
```

**Returns** :

```text
data content ostream with json format
```

## 8. vbs::LoanableCollection<T, N>::Iterator<X, Y>Class Template Reference

### 8.1. LoanableCollection()

```text
template<typename T , typename N = std::true_type>
vbs::LoanableCollection<T, N>::LoanableCollection ( ) [inline]

Default constructor. Initializes flat_data_ member.
```

### 8.2. ∼LoanableCollection()

```text
template<typename T , typename N = std::true_type>
vbs::LoanableCollection<T, N>::∼LoanableCollection ( ) [inline]

Destructor. Deletes the flat_data_ member and clears the data.
```

### 8.3. Iterator()

```text
template<typename T , typename N = std::true_type>
template<typename X , typename Y = std::true_type>
vbs::LoanableCollection<T, N>::Iterator<X, Y>::Iterator (
LoanableCollection<X, Y>∗data,
const size_t &index) [inline]

Constructor that initializes the Iterator with a LoanableCollection and an index.
```

**Parameters** :

```text
data Pointer to the associated LoanableCollection.
index Initial position of the iterator.
```

#### 8.3.1. operator"!=()

```text
template<typename T , typename N = std::true_type>
template<typename X , typename Y = std::true_type>
bool vbs::LoanableCollection<T, N>::Iterator<X, Y>::operator!= (
const Iterator<X, Y>&iter) [inline]

Inequality comparison operator.
```

**Parameters** :

```text
iter Another iterator to compare with.
```

**Returns** :

```text
True if the iterators do not point to the same position or are from different collections.
```

#### 8.3.2. operator∗()

```text
template<typename T , typename N = std::true_type>
template<typename X , typename Y = std::true_type>
std::shared_ptr `<X>`vbs::LoanableCollection<T, N>::Iterator<X, Y>::operator∗( ) [inline]

Dereference operator. Retrieves the data the iterator currently points to.
```

**Returns** :

```text
Shared pointer to the data.
```

#### 8.3.3. operator++()

```text
template<typename T , typename N = std::true_type>
template<typename X , typename Y = std::true_type>
Iterator<X, N>& vbs::LoanableCollection<T, N>::Iterator<X, Y>::operator++ ( ) [inline]

Prefix increment operator. Advances the iterator to the next position.
```

**Returns** :

```text
Reference to the incremented iterator.
```

#### 8.3.4. operator==()

```text
template<typename T , typename N = std::true_type>
template<typename X , typename Y = std::true_type>
bool vbs::LoanableCollection<T, N>::Iterator<X, Y>::operator== (
const Iterator<X, Y>&iter) [inline]

Equality comparison operator.
```

**Parameters** :

```text
iter Another iterator to compare with.
```

**Returns** :

```text
True if both iterators point to the same position in the same collection, false otherwise.
```

### 8.4. begin()

```text
template<typename T , typename N = std::true_type>
Iterator<T, N>vbs::LoanableCollection<T, N>::begin ( ) [inline]

Returns an iterator to the beginning of the collection.
```

**Returns** :

```text
Iterator pointing to the first data element.
```

### 8.5. clear()

```text
template<typename T , typename N = std::true_type>
void vbs::LoanableCollection<T, N>::clear ( ) [inline]

Clears the data vectors.
```

### 8.6. end()

```text
template<typename T , typename N = std::true_type>
Iterator<T, N>vbs::LoanableCollection<T, N>::end ( ) [inline]

Returns an iterator to the end of the collection.
```

**Returns** :

```text
Iterator pointing past the last data element.
```

### 8.7. get_flat_data()

```text
template<typename T , typename N = std::true_type>
LoanableCollectionFlatData∗vbs::LoanableCollection<T, N>::get_flat_data ( ) [inline]

Retrieves a pointer to the underlying LoanableCollectionFlatData instance.
```

**Returns** :

```text
Pointer to the LoanableCollectionFlatData instance.
```

### 8.8. get_ptr()

```text
template<typename T , typename N = std::true_type>
std::shared_ptr `<T>`vbs::LoanableCollection<T, N>::get_ptr (
size_ti) [inline]

Retrieves a shared pointer to data at a specified position.
```

**Parameters** :

```text
i Index of the data element.
```

**Returns** :

```text
Shared pointer to the data element.
```

### 8.9. length()

```text
template<typename T , typename N = std::true_type>
size_t vbs::LoanableCollection<T, N>::length ( ) const [inline]

Retrieves the number of data elements in the collection.
```

**Returns** :

```text
The number of data elements.
```

### 8.10 operator[1/2]

```text
template<typename T , typename N = std::true_type>
template<typename Enabler = N>
std::enable_if<Enabler::value, T>::type& vbs::LoanableCollection<T, N>::operator[] (
const size_t &i) [inline]

Overloaded index operator to access data at a specified position. This function template uses SFINAE (Substitution
Failure Is Not An Error) to ensure that the overload is enabled only when the value member of the Enabler type is
true. If the index i is greater than or equal to the length of the array, it returns the default data element. Otherwise,
depending on the value of data_from_, it returns the data element from the corresponding source.
```

**Template Parameters** :

```text
Enabler A type parameter, defaulting to N, used for SFINAE. This function is only enabled if Enabler::value is
true.
```

**Parameters** :

```text
i The index of the data at the specified position.
```

**Returns** :

```text
Reference to the data element at the specified position.
```

### 8.11 operator[2/2]

```text
template<typename T , typename N = std::true_type>
const T& vbs::LoanableCollection<T, N>::operator[] (
const size_t &i) const [inline]

Index operator to access data at a specified position.
```

**Parameters** :

```text
i the index of data.
```

**Returns** :

```text
Reference to the data element at the specified position.
```

## 9. vbs::LoanableCollectionFlatData Class Reference

### 9.1. LoanableCollectionFlatData()

```text
vbs::LoanableCollectionFlatData::LoanableCollectionFlatData ( )

Default constructor for LoanableCollectionFlatData.
```

**Note** :

```text
Thread-Safe: Yes
```

### 9.2. ∼LoanableCollectionFlatData()

```text
vbs::LoanableCollectionFlatData::∼LoanableCollectionFlatData ( )

Destructor for LoanableCollectionFlatData. Responsible for cleaning up any resources associated with the instance.
```

**Note** :

```text
Thread-Safe: Yes
```

### 9.3. get_instance()

```text
std::shared_ptr `<LoanableCollectionFlatDataImpl>`& vbs::LoanableCollectionFlatData::get_instance
( ) [inline]

Retrieves a pointer to the underlying LoanableCollectionFlatDataImpl instance.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

**Returns** :

```text
Pointer to the LoanableCollectionFlatDataImpl instance.
```

### 9.4. operator

```text
void∗vbs::LoanableCollectionFlatData::operator[] (
size_ti)

get data. T is the type of data
```

**Parameters** :

```text
i the index of data.
```

**Returns** :

```text
data.
```

## 10. vbs::LoanableCollectionPtr<T, N>Class Template Reference

### 10.1. LoanableCollectionPtr()

```text
template<typename T , typename N = std::true_type>
vbs::LoanableCollectionPtr<T, N>::LoanableCollectionPtr ( ) [inline]

LoanableCollectionPtr constructor.
```

### 10.2. ∼LoanableCollectionPtr()

```text
template<typename T , typename N = std::true_type>
vbs::LoanableCollectionPtr<T, N>::∼LoanableCollectionPtr ( ) [inline]

LoanableCollectionPtr Deonstructor.
```

### 10.3. clear()

```text
template<typename T , typename N = std::true_type>
void vbs::LoanableCollectionPtr<T, N>::clear ( ) [inline]

clear data vector
```

### 10.4. get_flat_data()

```text
template<typename T , typename N = std::true_type>
LoanableCollectionFlatData∗vbs::LoanableCollectionPtr<T, N>::get_flat_data ( ) [inline]

Retrieves a pointer to the underlying LoanableCollectionFlatData instance.
```

**Returns** :

```text
Pointer to the LoanableCollectionFlatData instance.
```

### 10.5. length()

```text
template<typename T , typename N = std::true_type>
size_t vbs::LoanableCollectionPtr<T, N>::length ( ) const [inline]

get the length of data vector.
```

**Returns** :

```text
length.
```

### 10.6. operator

```text
template<typename T , typename N = std::true_type>
const T& vbs::LoanableCollectionPtr<T, N>::operator[] (
const size_t &i) const [inline]

get data. T is the type of data
```

**Parameters** :

```text
i the index of data.
```

**Returns** :

```text
data.
```

## 11. vbs::LoanedSampleInfo Class Reference

### 11.1. LoanedSampleInfo()[1/3]

```text
vbs::LoanedSampleInfo::LoanedSampleInfo ( )

Constructor
```

**Note** :

```text
Thread-Safe: Yes
```

### 11.2. LoanedSampleInfo()[2/3]

```text
vbs::LoanedSampleInfo::LoanedSampleInfo (
const LoanedSampleInfo &sample_info)

Copy Constructor
```

**Note** :

```text
Thread-Safe: Yes
```

### 11.3. LoanedSampleInfo()[3/3]

```text
vbs::LoanedSampleInfo::LoanedSampleInfo (
boolvalid,
uint32_tlen,
int64_t stimestamp,
int64_t rtimestamp,
uint64_tpub_sequence_number,
uint64_trecept_sequence_number,
const E2EExceptionStatus &e2e_status)

Constructor with parameters
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
valid valid_data
len payload_len
stimestamp source_timestamp
rtimestamp reception_timestamp
pub_sequence_number publication_sequence_number
recept_sequence_number reception_sequence_number
e2e_status e2e_exception_status
```

### 11.4. ∼LoanedSampleInfo()

```text
vbs::LoanedSampleInfo::∼LoanedSampleInfo ( )

Deonstructor
```

**Note** :

```text
Thread-Safe: Yes
```

### 11.5. e2e_exception_status()

```text
E2EExceptionStatus vbs::LoanedSampleInfo::e2e_exception_status ( )

Retrieves the e2e exception status for when the data was received.
```

**Note** :

```text
Thread-Safe: Yes
```

**Returns** :

```text
e2e exception status.
```

### 11.6. payload_len()

```text
uint32_t vbs::LoanedSampleInfo::payload_len ( )

Retrieves the length of data before it was serialized.
```

**Note** :

```text
Thread-Safe: Yes
```

**Returns** :

```text
Length of the data in its original (unserialized) form.
```

### 11.7. publication_sequence_number()

```text
uint64_t vbs::LoanedSampleInfo::publication_sequence_number ( )

Retrieves the sequence number for the data's publication.
```

**Note** :

```text
Thread-Safe: Yes
```

**Returns** :

```text
Publication sequence number.
```

### 11.8. reception_sequence_number()

```text
uint64_t vbs::LoanedSampleInfo::reception_sequence_number ( )

Retrieves the sequence number for when the data was received.
```

**Note** :

```text
Thread-Safe: Yes
```

**Returns** :

```text
Reception sequence number.
```

### 11.9. reception_timestamp()

```text
int64_t vbs::LoanedSampleInfo::reception_timestamp ( )

Retrieves the timestamp when the data was received.
```

**Note** :

```text
Thread-Safe: Yes
```

**Returns** :

```text
Timestamp of the data's reception.
```

### 11.10 source_timestamp()

```text
int64_t vbs::LoanedSampleInfo::source_timestamp ( )

Retrieves the timestamp when the data was originally created.
```

**Note** :

```text
Thread-Safe: Yes
```

**Returns** :

```text
Timestamp of the data's creation.
```

### 11.11 valid_data()

```text
bool vbs::LoanedSampleInfo::valid_data ( )

Determines if the data at a given index is valid.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
i Index of the desired data sample.
```

**Returns** :

```text
true if data is valid; otherwise, false.
```

## 12. vbs::LoanedSamples<T, N>Class Template Reference

### 12.1. LoanedSamples()

```text
template<typename T , typename N = std::true_type>
vbs::LoanedSamples<T, N>::LoanedSamples ( ) [inline]

Default constructor for SampleInfo.
```

**Note** :

```text
Thread-Safe: Yes
```

### 12.2. ∼LoanedSamples()

```text
template<typename T , typename N = std::true_type>
vbs::LoanedSamples<T, N>::∼LoanedSamples ( ) [inline]

Destructor for SampleInfo. It's declared as virtual to ensure correct behavior when deleting objects through pointers-
to-base.
```

**Note** :

```text
Thread-Safe: Yes
```

### 12.3. begin()

```text
template<typename T , typename N = std::true_type>
LoanedSamplesIterator<T, N>vbs::LoanedSamples<T, N>::begin ( ) [inline]

Returns an iterator to the beginning of the collection.
```

**Note** :

```text
Thread-Safe: Yes
```

**Returns** :

```text
Iterator pointing to the first data element.
```

### 12.4. clear()

```text
template<typename T , typename N = std::true_type>
void vbs::LoanedSamples<T, N>::clear ( ) [inline]

Clears the data vectors.
```

**Note** :

```text
Thread-Safe: Yes
```

### 12.5. e2e_exception_status()

```text
template<typename T , typename N = std::true_type>
E2EExceptionStatus vbs::LoanedSamples<T, N>::e2e_exception_status (
const size_t &i) [inline]

Retrieves the e2e exception status for when the data was received.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
i Index of the desired data sample.
```

**Returns** :

```text
e2e exception status.
```

### 12.6. end()

```text
template<typename T , typename N = std::true_type>
LoanedSamplesIterator<T, N>vbs::LoanedSamples<T, N>::end ( ) [inline]

Returns an iterator to the end of the collection.
```

**Note** :

```text
Thread-Safe: Yes
```

**Returns** :

```text
Iterator pointing past the last data element.
```

### 12.7. get_ptr()

```text
template<typename T , typename N = std::true_type>
std::shared_ptr `<T>`vbs::LoanedSamples<T, N>::get_ptr (
size_ti) [inline]

Retrieves a shared pointer to data at a specified position.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
i Index of the data element.
```

**Returns** :

```text
Shared pointer to the data element.
```

### 12.8. length()

```text
template<typename T , typename N = std::true_type>
size_t vbs::LoanedSamples<T, N>::length ( ) const [inline]

Retrieves the number of data elements in the collection.
```

**Note** :

```text
Thread-Safe: Yes
```

**Returns** :

```text
The number of data elements.
```

### 12.9. operator[1/2]

```text
template<typename T , typename N = std::true_type>
template<typename Enabler = N>
std::enable_if<Enabler::value, T>::type& vbs::LoanedSamples<T, N>::operator[] (
const size_t &i) [inline]

Overloaded index operator to access data at a specified position. This function template uses SFINAE (Substitution
Failure Is Not An Error) to ensure that the overload is enabled only when the value member of the Enabler type is
true. If the index i is greater than or equal to the length of the array, it returns the default data element. Otherwise,
depending on the value of data_from_, it returns the data element from the corresponding source.
```

**Note** :

```text
Thread-Safe: Yes
```

**Template Parameters** :

```text
Enabler A type parameter, defaulting to N, used for SFINAE. This function is only enabled if Enabler::value is
true.
```

**Parameters** :

```text
i The index of the data at the specified position.
```

**Returns** :

```text
Reference to the data element at the specified position.
```

### 12.10 operator[2/2]

```text
template<typename T , typename N = std::true_type>
const T& vbs::LoanedSamples<T, N>::operator[] (
const size_t &i) [inline]

Index operator to access data at a specified position.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
i the index of data.
```

**Returns** :

```text
Reference to the data element at the specified position.
```

### 12.11 payload_len()

```text
template<typename T , typename N = std::true_type>
uint32_t vbs::LoanedSamples<T, N>::payload_len (
const size_t &i) [inline]

Retrieves the length of data before it was serialized.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
i Index of the desired data sample.
```

**Returns** :

```text
Length of the data in its original (unserialized) form.
```

### 12.12 publication_sequence_number()

```text
template<typename T , typename N = std::true_type>
uint64_t vbs::LoanedSamples<T, N>::publication_sequence_number (
const size_t &i) [inline]

Retrieves the sequence number for the data's publication.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
i Index of the desired data sample.
```

**Returns** :

```text
Publication sequence number.
```

### 12.13 reception_sequence_number()

```text
template<typename T , typename N = std::true_type>
uint64_t vbs::LoanedSamples<T, N>::reception_sequence_number (
const size_t &i) [inline]

Retrieves the sequence number for when the data was received.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
i Index of the desired data sample.
```

**Returns** :

```text
Reception sequence number.
```

### 12.14 reception_timestamp()

```text
template<typename T , typename N = std::true_type>
int64_t vbs::LoanedSamples<T, N>::reception_timestamp (
const size_t &i) [inline]

Retrieves the timestamp when the data was received.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
i Index of the desired data sample.
```

**Returns** :

```text
Timestamp of the data's reception.
```

### 12.15 source_timestamp()

```text
template<typename T , typename N = std::true_type>
int64_t vbs::LoanedSamples<T, N>::source_timestamp (
const size_t &i) [inline]

Retrieves the timestamp when the data was originally created.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
i Index of the desired data sample.
```

**Returns** :

```text
Timestamp of the data's creation.
```

### 12.16 valid_data()

```text
template<typename T , typename N = std::true_type>
bool vbs::LoanedSamples<T, N>::valid_data (
const size_t &i) [inline]

Determines if the data at a given index is valid.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
i Index of the desired data sample.
```

**Returns** :

```text
true if data is valid; otherwise, false.
```

## 13. vbs::LoanedSamplesIterator<T, N>Class Template Reference

### 13.1. LoanedSamplesIterator()

```text
template<typename T , typename N = std::true_type>
vbs::LoanedSamplesIterator<T, N>::LoanedSamplesIterator (
LoanedSamples<T, N>∗data,
const size_t &index) [inline]

Constructor that initializes the Iterator with a LoanableCollection and an index.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
data Pointer to the associated LoanableCollection.
index Initial position of the iterator.
```

### 13.2. get_data()[1/2]

```text
template<typename T , typename N = std::true_type>
template<typename Enabler = N>
std::enable_if<Enabler::value, T>::type& vbs::LoanedSamplesIterator<T, N>::get_data ( )
[inline]

get data. T is the type of data
```

**Note** :

```text
Thread-Safe: Yes
```

**Returns** :

```text
data.
```

### 13.3. get_data()[2/2]

```text
template<typename T , typename N = std::true_type>
const T vbs::LoanedSamplesIterator<T, N>::get_data ( ) const [inline]

get data. T is the type of data
```

**Note** :

```text
Thread-Safe: Yes
```

**Returns** :

```text
data.
```

### 13.4. get_info()

```text
template<typename T , typename N = std::true_type>
LoanedSampleInfo vbs::LoanedSamplesIterator<T, N>::get_info ( ) const [inline]

get info
```

**Note** :

```text
Thread-Safe: Yes
```

**Returns** :

```text
info.
```

### 13.5. get_ptr()

```text
template<typename T , typename N = std::true_type>
std::shared_ptr `<T>`vbs::LoanedSamplesIterator<T, N>::get_ptr ( ) [inline]

get_ptr. Retrieves the data the iterator currently points to.
```

**Note** :

```text
Thread-Safe: Yes
```

**Returns** :

```text
Shared pointer to the data.
```

### 13.6. operator"!=()

```text
template<typename T , typename N = std::true_type>
bool vbs::LoanedSamplesIterator<T, N>::operator!= (
const LoanedSamplesIterator<T, N>&iter) [inline]

Inequality comparison operator.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
iter Another iterator to compare with.
```

**Returns** :

```text
True if the iterators do not point to the same position or are from different collections.
```

### 13.7. operator∗()

```text
template<typename T , typename N = std::true_type>
std::shared_ptr `<T>`vbs::LoanedSamplesIterator<T, N>::operator∗( ) [inline]

Dereference operator. Retrieves the data the iterator currently points to.
```

**Note** :

```text
Thread-Safe: Yes
```

**Returns** :

```text
Shared pointer to the data.
```

### 13.8. operator++()

```text
template<typename T , typename N = std::true_type>
LoanedSamplesIterator<T, N>& vbs::LoanedSamplesIterator<T, N>::operator++ ( ) [inline]

Prefix increment operator. Advances the iterator to the next position.
```

**Note** :

```text
Thread-Safe: Yes
```

**Returns** :

```text
Reference to the incremented iterator.
```

### 13.9. operator==()

```text
template<typename T , typename N = std::true_type>
bool vbs::LoanedSamplesIterator<T, N>::operator== (
const LoanedSamplesIterator<T, N>&iter) [inline]

Equality comparison operator.
```

**Note** :

```text
Thread-Safe: Yes
```

**Parameters** :

```text
iter Another iterator to compare with.
```

**Returns** :

```text
True if both iterators point to the same position in the same collection, false otherwise.
```

## 14. vbs::SampleInfo Class Reference

### 14.1. SampleInfo()

```text
vbs::SampleInfo::SampleInfo ( )

Default constructor for SampleInfo.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

### 14.2. ∼SampleInfo()

```text
virtual vbs::SampleInfo::∼SampleInfo ( ) [virtual]

Destructor for SampleInfo. It's declared as virtual to ensure correct behavior when deleting objects through pointers-
to-base.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

### 14.3. clear()

```text
void vbs::SampleInfo::clear ( )

Clears all data samples currently stored.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

### 14.4. e2e_exception_status()

```text
E2EExceptionStatus vbs::SampleInfo::e2e_exception_status (
const size_t &i)

Retrieves the e2e exception status for when the data was received.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

**Parameters** :

```text
i Index of the desired data sample.
```

**Returns** :

```text
e2e exception status.
```

### 14.5. get_instance()

```text
std::shared_ptr `<SampleInfoImpl>`& vbs::SampleInfo::get_instance ( ) [inline]

Returns a pointer to the underlying SampleInfoImpl instance.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

**Returns** :

```text
Pointer to the SampleInfoImpl instance.
```

### 14.6. length()

```text
size_t vbs::SampleInfo::length ( ) const

Returns the number of data samples currently stored.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

**Returns** :

```text
Number of data samples.
```

### 14.7. payload_len()

```text
uint32_t vbs::SampleInfo::payload_len (
const size_t &i)

Retrieves the length of data before it was serialized.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

**Parameters** :

```text
i Index of the desired data sample.
```

**Returns** :

```text
Length of the data in its original (unserialized) form.
```

### 14.8. publication_sequence_number()

```text
uint64_t vbs::SampleInfo::publication_sequence_number (
const size_t &i)

Retrieves the sequence number for the data's publication.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

**Parameters** :

```text
i Index of the desired data sample.
```

**Returns** :

```text
Publication sequence number.
```

### 14.9. reception_sequence_number()

```text
uint64_t vbs::SampleInfo::reception_sequence_number (
const size_t &i)

Retrieves the sequence number for when the data was received.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

**Parameters** :

```text
i Index of the desired data sample.
```

**Returns** :

```text
Reception sequence number.
```

### 14.10 reception_timestamp()

```text
int64_t vbs::SampleInfo::reception_timestamp (
const size_t &i)

Retrieves the timestamp when the data was received.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

**Parameters** :

```text
i Index of the desired data sample.
```

**Returns** :

```text
Timestamp of the data's reception.
```

### 14.11 source_timestamp()

```text
int64_t vbs::SampleInfo::source_timestamp (
const size_t &i)

Retrieves the timestamp when the data was originally created.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

**Parameters** :

```text
i Index of the desired data sample.
```

**Returns** :

```text
Timestamp of the data's creation.
```

### 14.12 valid_data()

```text
bool vbs::SampleInfo::valid_data (
const size_t &i)

Determines if the data at a given index is valid.
```

**Note** :

```text
Thread-Safe: No
Lock-Free: No
```

**Parameters** :

```text
i Index of the desired data sample.
```

**Returns** :

```text
true if data is valid; otherwise, false.
```
