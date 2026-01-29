import sys
import numpy as np
import tensorflow as tf
import tensorflow.contrib.slim as slim
import scipy.io
from tensorflow.contrib.layers.python.layers import initializers
from tensorflow.python.ops import init_ops

if sys.version_info.major == 3:
    xrange = range


def im2uint8(x):
    if x.__class__ == tf.Tensor:
        return tf.cast(tf.clip_by_value(x, 0.0, 1.0) * 255.0, tf.uint8)
    else:
        t = np.clip(x, 0.0, 1.0) * 255.0
        return t.astype(np.uint8)


# def ResnetBlock(x, dim, ksize, scope='rb'):
#     with tf.variable_scope(scope):
#         net = slim.conv2d(x, dim, [ksize, ksize], activation_fn=None,  scope='conv1')
#         net = slim.batch_norm(net, activation_fn=tf.nn.elu, is_training=True)
#         net = slim.conv2d(net, dim, [ksize, ksize], activation_fn=None,  scope='conv2')
#         net = slim.batch_norm(net, activation_fn=tf.nn.elu, is_training=True)
#         return net + x
def ResnetBlock(x, dim, ksize, scope='rb'):
    with tf.variable_scope(scope):
        net = slim.conv2d(x, dim, [ksize, ksize], activation_fn=tf.nn.elu, scope='conv1')
        net = slim.conv2d(net, dim, [ksize, ksize], activation_fn=tf.nn.elu, scope='conv2')
        return net + x

def ResnetBlock_r(x, dim, ksize, r=1, scope='rb'):
    with tf.variable_scope(scope):
        net = slim.conv2d(x, dim, [ksize, ksize], rate=r, activation_fn=tf.nn.elu, scope='conv1')
        net = slim.conv2d(net, dim, [ksize, ksize], rate=r, activation_fn=tf.nn.elu, scope='conv2')
        return net + x

def ResnetBlock_dilated(x, dim, ksize, rate=1, scope='rb_d'):
    with tf.variable_scope(scope):
        in_channels = x.get_shape().as_list()[3]
        kernel = [ksize, ksize, in_channels, dim]
        filter_weight = slim.variable(name='weights',
                                      shape=kernel,
                                      initializer=initializers.xavier_initializer(),
                                      regularizer=None)
        bias = tf.Variable(tf.constant(0.0, shape=[dim]))
        net = tf.nn.atrous_conv2d(x, filter_weight, rate=rate, padding='SAME', scope='conv1') + bias
        net = tf.nn.elu(net)
        net = tf.nn.atrous_conv2d(net, filter_weight, rate=rate, padding='SAME', scope='conv2') + bias
        net = tf.nn.elu(net)
        return net + x

def rgb2gray(x):
    r,g,b = x[:, :, 0], x[:, :, 1], x[:, :, 2]
    gray = 0.2989 * r + 0.5870 * g + 0.1140 * b

    return gray

def loss_corr(fm1, fm2):
    x = tf.reshape(fm1, [-1])
    y = tf.reshape(fm2, [-1])
    x_mean = tf.reduce_mean(x)
    y_mean = tf.reduce_mean(y)
    xm = x - x_mean
    ym = y - y_mean
    xy = tf.reduce_sum(tf.multiply(xm, ym))
    x_sqrt = tf.sqrt(tf.reduce_sum(tf.square(xm)))
    y_sqrt = tf.sqrt(tf.reduce_sum(tf.square(ym)))
    loss_temp = xy / (x_sqrt * y_sqrt)
    loss = (loss_temp + 1) / 2.0
    return loss

def loss_cos(fm1, fm2):
    x = tf.reshape(fm1, [-1])
    y = tf.reshape(fm2, [-1])
    xy = tf.reduce_sum(tf.multiply(x, y))
    x_sqrt = tf.sqrt(tf.reduce_sum(tf.square(x)))
    y_sqrt = tf.sqrt(tf.reduce_sum(tf.square(y)))
    loss_temp = xy / (x_sqrt * y_sqrt)
    loss = (loss_temp + 1) / 2.0
    return loss

# vgg_path=scipy.io.loadmat('./VGG_Model/imagenet-vgg-verydeep-19.mat')
# print("[i] Loaded pre-trained vgg19 parameters")
# # build VGG19 to load pre-trained parameters
# def build_vgg19(input,reuse=False):
#     with tf.variable_scope("vgg19"):
#         if reuse:
#             tf.get_variable_scope().reuse_variables()
#         net={}
#         vgg_layers=vgg_path['layers'][0]
#         net['input']=input-np.array([123.6800, 116.7790, 103.9390]).reshape((1,1,1,3))
#         net['conv1_1']=build_net('conv',net['input'],get_weight_bias(vgg_layers,0),name='vgg_conv1_1')
#         net['conv1_2']=build_net('conv',net['conv1_1'],get_weight_bias(vgg_layers,2),name='vgg_conv1_2')
#         net['pool1']=build_net('pool',net['conv1_2'])
#         net['conv2_1']=build_net('conv',net['pool1'],get_weight_bias(vgg_layers,5),name='vgg_conv2_1')
#         net['conv2_2']=build_net('conv',net['conv2_1'],get_weight_bias(vgg_layers,7),name='vgg_conv2_2')
#         net['pool2']=build_net('pool',net['conv2_2'])
#         net['conv3_1']=build_net('conv',net['pool2'],get_weight_bias(vgg_layers,10),name='vgg_conv3_1')
#         net['conv3_2']=build_net('conv',net['conv3_1'],get_weight_bias(vgg_layers,12),name='vgg_conv3_2')
#         net['conv3_3']=build_net('conv',net['conv3_2'],get_weight_bias(vgg_layers,14),name='vgg_conv3_3')
#         net['conv3_4']=build_net('conv',net['conv3_3'],get_weight_bias(vgg_layers,16),name='vgg_conv3_4')
#         net['pool3']=build_net('pool',net['conv3_4'])
#         net['conv4_1']=build_net('conv',net['pool3'],get_weight_bias(vgg_layers,19),name='vgg_conv4_1')
#         net['conv4_2']=build_net('conv',net['conv4_1'],get_weight_bias(vgg_layers,21),name='vgg_conv4_2')
#         net['conv4_3']=build_net('conv',net['conv4_2'],get_weight_bias(vgg_layers,23),name='vgg_conv4_3')
#         net['conv4_4']=build_net('conv',net['conv4_3'],get_weight_bias(vgg_layers,25),name='vgg_conv4_4')
#         net['pool4']=build_net('pool',net['conv4_4'])
#         net['conv5_1']=build_net('conv',net['pool4'],get_weight_bias(vgg_layers,28),name='vgg_conv5_1')
#         net['conv5_2']=build_net('conv',net['conv5_1'],get_weight_bias(vgg_layers,30),name='vgg_conv5_2')
#         return net
#
# def build_net(ntype,nin,nwb=None,name=None):
#     if ntype == 'conv':
#         return tf.nn.relu(tf.nn.conv2d(nin,nwb[0],strides=[1,1,1,1],padding='SAME',name=name)+nwb[1])
#     elif ntype == 'pool':
#         return tf.nn.avg_pool(nin,ksize=[1,2,2,1],strides=[1,2,2,1],padding='SAME')
#
# def get_weight_bias(vgg_layers,i):
#     weights=vgg_layers[i][0][0][2][0][0]
#     weights=tf.constant(weights)
#     bias=vgg_layers[i][0][0][2][0][1]
#     bias=tf.constant(np.reshape(bias,(bias.size)))
#     return weights,bias