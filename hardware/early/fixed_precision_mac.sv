// Fixed-precision streaming dot-product baseline for the ECE 6005 project.
// The 4-bit signed weight input is the high nibble of an INT8 quantized code.
// The represented base code is therefore (weight_hi << 4).
module fixed_precision_mac #(
    parameter ACT_W = 8,
    parameter ACC_W = 32
) (
    input  logic                      clk,
    input  logic                      rst_n,
    input  logic                      start,
    input  logic                      valid,
    input  logic                      last,
    input  logic signed [3:0]         weight_hi,
    input  logic signed [ACT_W-1:0]   activation,
    output logic signed [ACC_W-1:0]   result,
    output logic                      done
);
    logic signed [ACC_W-1:0] acc;
    logic signed [ACT_W+3:0] product_hi;
    logic signed [ACC_W-1:0] product_base;

    always_comb begin
        product_hi  = $signed(weight_hi) * $signed(activation);
        // high nibble represents multiples of 16 in the INT8 code.
        product_base = $signed(product_hi) <<< 4;
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            acc    <= '0;
            result <= '0;
            done   <= 1'b0;
        end else begin
            done <= 1'b0;
            if (start)
                acc <= '0;

            if (valid) begin
                if (last) begin
                    result <= (start ? '0 : acc) + product_base;
                    acc    <= '0;
                    done   <= 1'b1;
                end else begin
                    acc <= (start ? '0 : acc) + product_base;
                end
            end
        end
    end
endmodule
