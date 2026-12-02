// GGUF Q4_0 (format 0), Q8_0 (1), Q2_0 (2), little-endian 32-bit input.
// One block = FP16 scale followed by packed codes. Final word is zero padded.
// Activations are signed INT8, loaded before start; their scale is external.
// result_scaled = exact dot(codes, activations) * weight_scale * 2^24.
// Finite FP16 scale required; invalid format / nonfinite scale sets error.
module packed_block_mac #(parameter SLICE_BITS=4)(
    input wire clk, rst_n,
    input wire start,
    input wire [1:0] format,
    output wire start_ready,
    input wire act_we,
    input wire [5:0] act_addr,
    input wire signed [7:0] act_data,
    input wire [31:0] in_data,
    input wire in_valid,
    output wire in_ready,
    output reg out_valid,
    input wire out_ready,
    output reg signed [23:0] result_dot,
    output reg signed [63:0] result_scaled,
    output reg error,
    output reg [15:0] compute_cycles,
    output reg [15:0] input_stalls,
    output reg [7:0] accepted_words
);
    localparam IDLE=0, LOAD=1, MAC=2, SCALE=3, OUT=4;
    reg [2:0] state;
    reg [1:0] fmt;
    reg [3:0] word_index;
    reg [5:0] index;
    reg low_phase;
    reg [287:0] packed_data;
    reg signed [7:0] acts [0:63];
    reg signed [23:0] acc;
    reg [7:0] code_byte;
    reg [3:0] nibble;
    reg signed [3:0] w4;
    reg signed [7:0] w8;
    reg signed [23:0] term;
    wire signed [7:0] a=acts[index];
    wire [15:0] scale_bits=packed_data[15:0];
    wire [10:0] mantissa={|scale_bits[14:10],scale_bits[9:0]};
    wire signed [35:0] scale_product=$signed(acc)*$signed({1'b0,mantissa});
    wire signed [63:0] scale_wide={{28{scale_product[35]}},scale_product};
    wire [4:0] shift=(scale_bits[14:10]==0)?0:scale_bits[14:10]-1'b1;
    wire signed [63:0] shifted=scale_wide<<<shift;
    assign start_ready=(state==IDLE);
    assign in_ready=(state==LOAD);
    always @(posedge clk) if(act_we && state==IDLE) acts[act_addr]<=act_data;

    always @* begin
        code_byte=0; nibble=0; w4=0; w8=0;
        if(fmt==0) begin
            code_byte=packed_data[16+8*index[3:0]+:8];
            nibble=index[4]?code_byte[7:4]:code_byte[3:0];
            w4=$signed(nibble ^ 4'h8); // unsigned code minus 8
            w8={{4{w4[3]}},w4};
        end else if(fmt==1) begin
            code_byte=packed_data[16+8*index[4:0]+:8];
            nibble=low_phase?code_byte[3:0]:code_byte[7:4];
            w4=$signed(nibble); w8=$signed(code_byte);
        end else begin
            code_byte=packed_data[16+8*index[5:2]+:8];
            nibble=(code_byte >> (2*index[1:0])) & 8'h03;
            w4=$signed(nibble)-4'sd1; w8={{4{w4[3]}},w4};
        end
    end
    generate if(SLICE_BITS==4) begin: narrow
        wire signed [11:0] product=w4*a;
        wire signed [23:0] p={{12{product[11]}},product};
        wire signed [23:0] ae={{16{a[7]}},a};
        always @* begin
            term=p;
            if(fmt==1) begin
                if(!low_phase) term=p<<<4;
                else if(nibble[3]) term=p+(ae<<<4); // low nibble is unsigned
            end
        end
    end else begin: wide
        wire signed [15:0] product=w8*a;
        always @* term={{8{product[15]}},product};
    end endgenerate

    always @(posedge clk) begin
        if(!rst_n) begin
            state<=IDLE;fmt<=0;word_index<=0;index<=0;low_phase<=0;
            packed_data<=0;acc<=0;out_valid<=0;result_dot<=0;
            result_scaled<=0;error<=0;compute_cycles<=0;input_stalls<=0;accepted_words<=0;
        end else begin
            case(state)
            IDLE: if(start) begin
                fmt<=format;word_index<=0;index<=0;low_phase<=0;acc<=0;
                error<=0;compute_cycles<=0;input_stalls<=0;accepted_words<=0;
                if(format==3) begin error<=1;out_valid<=1;result_dot<=0;result_scaled<=0;state<=OUT;end
                else state<=LOAD;
            end
            LOAD: if(in_valid) begin
                packed_data[32*word_index+:32]<=in_data;
                accepted_words<=accepted_words+1'b1;
                if(word_index==((fmt==1)?8:4)) begin state<=MAC;index<=0;low_phase<=0;end
                else word_index<=word_index+1'b1;
            end else input_stalls<=input_stalls+1'b1;
            MAC: begin
                acc<=acc+term; compute_cycles<=compute_cycles+1'b1;
                if(fmt==1 && SLICE_BITS==4 && !low_phase) low_phase<=1;
                else begin
                    low_phase<=0;
                    if(index==((fmt==2)?63:31))state<=SCALE;
                    else index<=index+1'b1;
                end
            end
            SCALE: begin
                result_dot<=acc;
                result_scaled<=scale_bits[15]?-shifted:shifted;
                error<=(&scale_bits[14:10]);out_valid<=1;state<=OUT;
            end
            OUT: if(out_ready) begin out_valid<=0;state<=IDLE;end
            default:state<=IDLE;
            endcase
        end
    end
endmodule
