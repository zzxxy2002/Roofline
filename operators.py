from operator_base import Operator


class SoftMax(Operator):
    def __init__(self, dim, weights=None, data_size=4):
        super().__init__(dim=dim, weights=weights, data_size=data_size)
        self.op_type = 'SoftMax'

    def get_effective_dim_len(self):
        return 2

    def get_tensors(self):
        B, L = self.dim[:self.get_effective_dim_len()]
        input_a = B * L
        input_b = 0
        output = B * L
        return input_a, input_b, output

    def get_num_ops(self):
        B, L = self.dim[:self.get_effective_dim_len()]
        exp_ops = self.get_ops_weights("exp")
        div_ops = self.get_ops_weights("div")
        add_ops = self.get_ops_weights("add")
        num_ops = B * (L * exp_ops + (L - 1) * add_ops + L * div_ops)
        return num_ops


class layer_norm(Operator):
    def __init__(self, dim, weights=None, data_size=4):
        super().__init__(dim=dim, weights=weights, data_size=data_size)
        self.op_type = 'layer_norm'

    def get_effective_dim_len(self):
        return 3

    def get_tensors(self):
        B, X, Y = self.dim[:self.get_effective_dim_len()]
        input_a = B * X * Y
        input_b = 0
        output = B * X * Y
        return input_a, input_b, output

    def get_num_ops(self):
        B, X, Y = self.dim[:self.get_effective_dim_len()]
        add_ops = self.get_ops_weights("add")
        sub_ops = self.get_ops_weights("sub")
        div_ops = self.get_ops_weights("div")
        mul_ops = self.get_ops_weights("mul")
        sqrt_ops = self.get_ops_weights("sqrt")

        num_ops = B * X * (
            (Y - 1) * add_ops +       # mean
            Y * sub_ops +             # x - mean
            Y * mul_ops +             # (x - mean)^2
            (Y - 1) * add_ops +       # variance sum
            div_ops + sqrt_ops +      # std dev
            Y * sub_ops +             # normalize step 1
            Y * div_ops               # normalize step 2
        )
        return num_ops


class GEMM(Operator):
    def __init__(self, dim, weights=None, data_size=4):
        super().__init__(dim=dim, weights=weights, data_size=data_size)
        self.op_type = 'GEMM'

    def get_effective_dim_len(self):
        return 4

    def get_tensors(self):
        B, M, N, K = self.dim[:self.get_effective_dim_len()]
        input_a = B * M * K
        input_b = K * N
        output = B * M * N
        return input_a, input_b, output

    def get_num_ops(self):
        B, M, N, K = self.dim[:self.get_effective_dim_len()]
        mul_ops = self.get_ops_weights("mul")
        add_ops = self.get_ops_weights("add")
        num_ops = B * M * N * (K * mul_ops + (K - 1) * add_ops)
        return num_ops


class attention(Operator):
    def __init__(self, dim, weights=None, data_size=4):
        super().__init__(dim=dim, weights=weights, data_size=data_size)
        self.op_type = 'attention'

    def get_effective_dim_len(self):
        return 4

    def get_tensors(self):
        B, M, N, K = self.dim[:self.get_effective_dim_len()]
        input_a = B * M * K
        input_b = B * K * N * 3
        output = B * M * N
        return input_a, input_b, output

    def get_num_ops(self):
        B, M, N, K = self.dim[:self.get_effective_dim_len()]
        mul = self.get_ops_weights("mul")
        add = self.get_ops_weights("add")
        div = self.get_ops_weights("div")
        exp = self.get_ops_weights("exp")

        qkv = 3 * B * M * N * (K * mul + (K - 1) * add)
        qk = B * M * M * (N * mul + (N - 1) * add)
        scale = B * M * M * div
        softmax = B * M * (M * exp + (M - 1) * add + M * div)
        out = B * M * N * (M * mul + (M - 1) * add)

        return qkv + qk + scale + softmax + out


class Convolution(Operator):
    def __init__(self, dim, kernel_size, stride=1, padding=0, weights=None, data_size=4):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        super().__init__(dim=dim, weights=weights, data_size=data_size)
        self.op_type = 'Convolution'


    def get_effective_dim_len(self):
        return 4

    def get_output_dims(self):
        B, C_in, H_in, W_in = self.dim[:self.get_effective_dim_len()]
        K_h, K_w = self.kernel_size
        H_out = (H_in + 2 * self.padding - K_h) // self.stride + 1
        W_out = (W_in + 2 * self.padding - K_w) // self.stride + 1
        return B, H_out, W_out

    def get_tensors(self):
        B, C_in, H_in, W_in = self.dim[:self.get_effective_dim_len()]
        C_out = C_in  # simplifying assumption
        K_h, K_w = self.kernel_size
        H_out, W_out = self.get_output_dims()[1:]

        input_a = B * C_in * H_in * W_in
        input_b = C_out * C_in * K_h * K_w
        output = B * C_out * H_out * W_out

        return input_a, input_b, output

    def get_num_ops(self):
        B, C_in, H_in, W_in = self.dim[:self.get_effective_dim_len()]
        C_out = C_in  # simplifying assumption
        K_h, K_w = self.kernel_size
        H_out, W_out = self.get_output_dims()[1:]

        mul_ops = self.get_ops_weights("mul")
        add_ops = self.get_ops_weights("add")

        ops_per_output = K_h * K_w * C_in * mul_ops + (K_h * K_w * C_in - 1) * add_ops
        total_outputs = B * C_out * H_out * W_out
        num_ops = total_outputs * ops_per_output
        return num_ops
