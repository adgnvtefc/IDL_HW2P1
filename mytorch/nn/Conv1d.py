# Do not import any additional 3rd party external libraries as they will not
# be available to AutoLab and are not needed (or allowed)

import numpy as np
from resampling import *


class Conv1d_stride1():
    def __init__(self, in_channels, out_channels, kernel_size, weight_init_fn=None, bias_init_fn=None):
        # Do not modify this method
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

        if weight_init_fn is None:
            self.W = np.random.normal(
                0, 1.0, (out_channels, in_channels, kernel_size))
        else:
            self.W = weight_init_fn(out_channels, in_channels, kernel_size)

        if bias_init_fn is None:
            self.b = np.zeros(out_channels)
        else:
            self.b = bias_init_fn(out_channels)

        self.dLdW = np.zeros(self.W.shape)
        self.dLdb = np.zeros(self.b.shape)

    def forward(self, A):
        """
        Argument:
            A (np.array): (batch_size, in_channels, input_size)
        Return:
            Z (np.array): (batch_size, out_channels, output_size)
        """
        self.A = A
        input_size = A.shape[2]
        #print(f"batch size: {A.shape[0]}")
        #print(f"input size: {input_size}")
        output_size = input_size - self.kernel_size + 1
        #print(f"output_size: {output_size}")
        #print(f"out channels: {self.out_channels}")
        Z = np.zeros(shape=(A.shape[0], self.out_channels, output_size))  # TODO
        for i in range(input_size - self.kernel_size + 1):
            conv = np.tensordot(A[:, :, i : i + self.kernel_size], self.W, axes=([1, 2], [1, 2]))
            #print(conv)
            #print(conv.shape)
            Z[:, :, i] = conv + self.b
        #print(f"z shape {Z.shape}")

        return Z

    def backward(self, dLdZ):
        """
        Argument:
            dLdZ (np.array): (batch_size, out_channels, output_size)
        Return:
            dLdA (np.array): (batch_size, in_channels, input_size)
        """
        self.dLdW = np.zeros(self.W.shape) # TODO
        for i in range(self.W.shape[2]):
            conv = np.tensordot(dLdZ, self.A[:, :, i : i + dLdZ.shape[2]], axes=([0, 2], [0, 2]))
            self.dLdW[:, :, i] = conv
        
        self.dLdb = np.sum(dLdZ, axis=(0, 2)) # TODO
        dLdA = np.zeros_like(self.A) # TODO

        flipped_w = self.W[:, :, ::-1]
        pad_width = self.kernel_size - 1
        padded_dLdZ = np.pad(dLdZ, ((0,0), (0,0), (pad_width, pad_width)))
        
        input_size = self.A.shape[2]
        for i in range(input_size):
            conv = np.tensordot(padded_dLdZ[:, :, i : i + self.kernel_size], flipped_w, axes=([1, 2], [0, 2]))
            dLdA[:, :, i] = conv
        return dLdA


class Conv1d():
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding = 0, weight_init_fn=None, bias_init_fn=None):
        # Do not modify the variable names
        self.stride = stride
        self.pad = padding
        
        # Initialize Conv1d() and Downsample1d() isntance
        self.conv1d_stride1 = Conv1d_stride1(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, weight_init_fn=weight_init_fn, bias_init_fn=bias_init_fn) # TODO
        self.downsample1d = Downsample1d(downsampling_factor=stride)  # TODO

    def forward(self, A):
        """
        Argument:
            A (np.array): (batch_size, in_channels, input_size)
        Return:
            Z (np.array): (batch_size, out_channels, output_size)
        """
        self.A = A
        # Pad the input appropriately using np.pad() function
        # TODO
        A = np.pad(A, ((0,0), (0,0), (self.pad, self.pad)))

        # Call Conv1d_stride1
        # TODO
        Z_raw = self.conv1d_stride1.forward(A)

        # downsample
        Z = self.downsample1d.forward(Z_raw)  # TODO

        return Z

    def backward(self, dLdZ):
        """
        Argument:
            dLdZ (np.array): (batch_size, out_channels, output_size)
        Return:
            dLdA (np.array): (batch_size, in_channels, input_size)
        """
        # Call downsample1d backward
        # TODO
        dLdDown = self.downsample1d.backward(dLdZ)

        # Call Conv1d_stride1 backward
        dLdA = self.conv1d_stride1.backward(dLdDown)  # TODO

        # Unpad the gradient
        # TODO
        dLdA = dLdA[:, :, self.pad : dLdA.shape[2] - self.pad]

        return dLdA
