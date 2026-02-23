import numpy as np
from resampling import *


class MaxPool2d_stride1():
    def __init__(self, kernel):
        self.kernel = kernel

    def forward(self, A):
        """
        Argument:
            A (np.array): (batch_size, in_channels, input_width, input_height)
        Return:
            Z (np.array): (batch_size, out_channels, output_width, output_height)
        """
        self.A = A
        input_width, input_height = A.shape[2], A.shape[3]
        output_height = input_height - self.kernel + 1
        output_width = input_width - self.kernel + 1
        Z = np.zeros(shape=(A.shape[0], A.shape[1], output_height, output_width))
        self.Z_ind = np.zeros(shape=(A.shape[0], A.shape[1], output_height, output_width), dtype=int)

        for i in range(output_height):
            for j in range(output_width):
                window = A[:, :, i : i + self.kernel, j : j + self.kernel]
                Z[:, :, i, j] = np.max(window, axis=(2, 3))
                self.Z_ind[:, :, i, j] = np.argmax(window.reshape(A.shape[0], A.shape[1], -1), axis=2)

        return Z

    def backward(self, dLdZ):
        """
        Argument:
            dLdZ (np.array): (batch_size, out_channels, output_width, output_height)
        Return:
            dLdA (np.array): (batch_size, in_channels, input_width, input_height)
        """
        dLdA = np.zeros_like(self.A)
        output_height, output_width = dLdZ.shape[2], dLdZ.shape[3]

        for i in range(output_height):
            for j in range(output_width):
                flat_idx = self.Z_ind[:, :, i, j]
                local_row, local_col = np.unravel_index(flat_idx, (self.kernel, self.kernel))
                grad = dLdZ[:, :, i, j]  
                b_idx = np.arange(self.A.shape[0])[:, None]  
                c_idx = np.arange(self.A.shape[1])[None, :]  
                np.add.at(dLdA, (b_idx, c_idx, i + local_row, j + local_col), grad)

        return dLdA


class MeanPool2d_stride1():
    def __init__(self, kernel):
        self.kernel = kernel

    def forward(self, A):
        """
        Argument:
            A (np.array): (batch_size, in_channels, input_width, input_height)
        Return:
            Z (np.array): (batch_size, out_channels, output_width, output_height)
        """
        self.A = A
        input_width, input_height = A.shape[2], A.shape[3]
        output_height = input_height - self.kernel + 1
        output_width = input_width - self.kernel + 1
        Z = np.zeros(shape=(A.shape[0], A.shape[1], output_height, output_width))
        self.Z_ind = np.zeros(shape=(A.shape[0], A.shape[1], output_height, output_width), dtype=int)

        for i in range(output_height):
            for j in range(output_width):
                window = A[:, :, i : i + self.kernel, j : j + self.kernel]
                Z[:, :, i, j] = np.mean(window, axis=(2, 3))

        return Z

    def backward(self, dLdZ):
        """
        Argument:
            dLdZ (np.array): (batch_size, out_channels, output_width, output_height)
        Return:
            dLdA (np.array): (batch_size, in_channels, input_width, input_height)
        """
        dLdA = np.zeros_like(self.A)
        output_height, output_width = dLdZ.shape[2], dLdZ.shape[3]

        for i in range(output_height):
            for j in range(output_width):
                dLdA[:, :, i : i + self.kernel, j : j + self.kernel] += (dLdZ[:, :, i, j] / (self.kernel ** 2))[:, :, None, None]

        return dLdA


class MaxPool2d():
    def __init__(self, kernel, stride):
        self.kernel = kernel
        self.stride = stride

        # Create an instance of MaxPool2d_stride1
        self.maxpool2d_stride1 = MaxPool2d_stride1(kernel)  # TODO
        self.downsample2d = Downsample2d(stride)  # TODO

    def forward(self, A):
        """
        Argument:
            A (np.array): (batch_size, in_channels, input_width, input_height)
        Return:
            Z (np.array): (batch_size, out_channels, output_width, output_height)
        """

        return self.downsample2d.forward(self.maxpool2d_stride1.forward(A))

    def backward(self, dLdZ):
        """
        Argument:
            dLdZ (np.array): (batch_size, out_channels, output_width, output_height)
        Return:
            dLdA (np.array): (batch_size, in_channels, input_width, input_height)
        """
        return self.maxpool2d_stride1.backward(self.downsample2d.backward(dLdZ))


class MeanPool2d():

    def __init__(self, kernel, stride):
        self.kernel = kernel
        self.stride = stride

        # Create an instance of MaxPool2d_stride1
        self.meanpool2d_stride1 = MeanPool2d_stride1(kernel)  # TODO
        self.downsample2d = Downsample2d(stride)  # TODO

    def forward(self, A):
        """
        Argument:
            A (np.array): (batch_size, in_channels, input_width, input_height)
        Return:
            Z (np.array): (batch_size, out_channels, output_width, output_height)
        """
        return self.downsample2d.forward(self.meanpool2d_stride1.forward(A))

    def backward(self, dLdZ):
        """
        Argument:
            dLdZ (np.array): (batch_size, out_channels, output_width, output_height)
        Return:
            dLdA (np.array): (batch_size, in_channels, input_width, input_height)
        """
        return self.meanpool2d_stride1.backward(self.downsample2d.backward(dLdZ))
