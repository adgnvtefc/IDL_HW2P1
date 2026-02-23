import numpy as np
from resampling import *


class Conv2d_stride1():
    def __init__(self, in_channels, out_channels, kernel_size, weight_init_fn=None, bias_init_fn=None):
        # Do not modify this method
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

        if weight_init_fn is None:
            self.W = np.random.normal(
                0, 1.0, (out_channels, in_channels, kernel_size, kernel_size))
        else:
            self.W = weight_init_fn(
                out_channels,
                in_channels,
                kernel_size,
                kernel_size)

        if bias_init_fn is None:
            self.b = np.zeros(out_channels)
        else:
            self.b = bias_init_fn(out_channels)

        self.dLdW = np.zeros(self.W.shape)
        self.dLdb = np.zeros(self.b.shape)

    def forward(self, A):
        """
        Argument:
            A (np.array): (batch_size, in_channels, input_height, input_width)
        Return:
            Z (np.array): (batch_size, out_channels, output_height, output_width)
        """
        self.A = A

        input_height = A.shape[2]
        input_width = A.shape[3]
        output_height = input_height - self.kernel_size + 1
        output_width = input_width - self.kernel_size + 1
        Z = np.zeros(shape=(A.shape[0], self.out_channels, output_height, output_width))  # TODO

        for i in range(input_height - self.kernel_size + 1):
            for j in range(input_width - self.kernel_size + 1):
                conv = np.tensordot(A[:, :, i : i + self.kernel_size, j : j + self.kernel_size], self.W, axes=([1, 2, 3], [1, 2, 3]))
                Z[:, :, i, j] = conv + self.b

        return Z

    def backward(self, dLdZ):
        """
        Argument:
            dLdZ (np.array): (batch_size, out_channels, output_height, output_width)
        Return:
            dLdA (np.array): (batch_size, in_channels, input_height, input_width)
        """
        self.dLdW = np.zeros(self.W.shape)  # TODO
        for i in range(self.W.shape[2]):
            for j in range(self.W.shape[3]):
                conv = np.tensordot(dLdZ, self.A[:, :, i : i + dLdZ.shape[2], j : j + dLdZ.shape[3]], axes=([0, 2, 3], [0, 2, 3]))
                self.dLdW[:, :, i, j] = conv
        self.dLdb = np.sum(dLdZ, axis=(0, 2, 3)) # TODO
        dLdA = np.zeros(self.A.shape)  # TODO
        padding = self.kernel_size - 1
        padded_dLdZ = np.pad(dLdZ, ((0,0), (0,0), (padding, padding), (padding, padding)))
        flipped_w = self.W[:, :, ::-1, ::-1]

        input_height = self.A.shape[2]
        input_width = self.A.shape[3]
        for i in range(input_height):
            for j in range(input_width):
                conv = np.tensordot(padded_dLdZ[:, :, i : i + self.kernel_size, j : j + self.kernel_size], flipped_w, axes=([1, 2, 3], [0, 2, 3]))
                dLdA[:, :, i, j] = conv

        return dLdA


class Conv2d():
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding=0, weight_init_fn=None, bias_init_fn=None):
        # Do not modify the variable names
        self.stride = stride
        self.pad = padding

        # Initialize Conv2d() and Downsample2d() isntance
        self.conv2d_stride1 = Conv2d_stride1(in_channels, out_channels, kernel_size, weight_init_fn, bias_init_fn)  # TODO
        self.downsample2d = Downsample2d(stride)  # TODO

    def forward(self, A):
        """
        Argument:
            A (np.array): (batch_size, in_channels, input_height, input_width)
        Return:
            Z (np.array): (batch_size, out_channels, output_height, output_width)
        """
        # Pad the input appropriately using np.pad() function
        # TODO
        A = np.pad(A, ((0,0), (0,0), (self.pad, self.pad), (self.pad, self.pad)))

        # Call Conv2d_stride1
        # TODO
        Z_raw = self.conv2d_stride1.forward(A)

        # downsample
        Z = self.downsample2d.forward(Z_raw)  # TODO

        return Z

    def backward(self, dLdZ):
        """
        Argument:
            dLdZ (np.array): (batch_size, out_channels, output_height, output_width)
        Return:
            dLdA (np.array): (batch_size, in_channels, input_height, input_width)
        """
        # Call downsample1d backward
        # TODO
        dLdDown = self.downsample2d.backward(dLdZ)

        # Call Conv1d_stride1 backward
        dLdA = self.conv2d_stride1.backward(dLdDown)  # TODO

        # Unpad the gradient
        # TODO
        dLdA = dLdA[:, :, self.pad : dLdA.shape[2] - self.pad, self.pad : dLdA.shape[3] - self.pad]

        return dLdA
