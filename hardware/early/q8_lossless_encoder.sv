// Exact Q8_0 compressor. The FPGA chooses raw/Rice-4/Rice-5/Rice-6.
// Input: 9 little-endian 32-bit words containing a 34-byte block (last 2 bytes ignored).
// Output: 2-bit mode, unchanged 16-bit scale, encoded 32 weight codes; LSB first.
// out_bits reports 1..32 valid bits in each word. Host joins bits, not padded words.
// The raw block never exceeds 274 valid output bits, including the mode tag.
module q8_lossless_encoder(
    input wire clk,rst_n,start,
    output wire start_ready,
    input wire [31:0] in_data,
    input wire in_valid,
    output wire in_ready,
    output wire [31:0] out_data,
    output wire [5:0] out_bits,
    output wire out_last,out_valid,
    input wire out_ready,
    output reg [8:0] total_bits,
    output reg [1:0] selected_mode,
    output reg [15:0] input_stalls,
    output reg [15:0] output_stalls
);
    localparam IDLE=0,LOAD=1,SCAN=2,SELECT=3,ENCODE=4,OUTPUT=5;
    reg [2:0] state;
    reg [3:0] word_index;
    reg [4:0] index;
    reg [287:0] input_buffer,output_buffer;
    reg [9:0] cost4,cost5,cost6;
    reg [8:0] position,remaining;
    wire [7:0] q=input_buffer[16+8*index+:8];
    wire [7:0] u=(q<<1)^{8{q[7]}};
    reg [9:0] best;
    reg [1:0] mode;
    reg [3:0] k;
    reg [4:0] quotient;
    reg [5:0] code_length;
    reg [31:0] code;
    reg [287:0] extended_code;
    assign start_ready=(state==IDLE);
    assign in_ready=(state==LOAD);
    assign out_valid=(state==OUTPUT);
    assign out_data=output_buffer[31:0];
    assign out_last=(remaining<=32);
    assign out_bits=(remaining>=32)?6'd32:remaining[5:0];
    always @* begin
        mode=0;best=256;
        if(cost4<best)begin mode=1;best=cost4;end
        if(cost5<best)begin mode=2;best=cost5;end
        if(cost6<best)begin mode=3;best=cost6;end
        k={2'b0,selected_mode}+4'd3;
        quotient=u>>k;
        code_length=8;code={24'b0,q};
        if(selected_mode!=0)begin
            code_length=quotient+1+k;
            code=(32'd1<<quotient)|((u & ((32'd1<<k)-1))<<(quotient+1));
        end
        extended_code={{256{1'b0}},code};
    end
    always @(posedge clk)begin
        if(!rst_n)begin
            state<=IDLE;word_index<=0;index<=0;input_buffer<=0;output_buffer<=0;
            cost4<=160;cost5<=192;cost6<=224;position<=0;remaining<=0;
            total_bits<=0;selected_mode<=0;input_stalls<=0;output_stalls<=0;
        end else case(state)
        IDLE:if(start)begin
            word_index<=0;index<=0;cost4<=160;cost5<=192;cost6<=224;
            input_stalls<=0;output_stalls<=0;state<=LOAD;
        end
        LOAD:if(in_valid)begin
            input_buffer[32*word_index+:32]<=in_data;
            if(word_index==8)begin index<=0;state<=SCAN;end
            else word_index<=word_index+1'b1;
        end else input_stalls<=input_stalls+1'b1;
        SCAN:begin
            cost4<=cost4+(u>>4);cost5<=cost5+(u>>5);cost6<=cost6+(u>>6);
            if(index==31)state<=SELECT;else index<=index+1'b1;
        end
        SELECT:begin
            selected_mode<=mode;total_bits<=best+18;remaining<=best+18;
            output_buffer<={{270{1'b0}},input_buffer[15:0],mode};
            position<=18;index<=0;state<=ENCODE;
        end
        ENCODE:begin
            output_buffer<=output_buffer|(extended_code<<position);
            position<=position+code_length;
            if(index==31)state<=OUTPUT;else index<=index+1'b1;
        end
        OUTPUT:if(out_ready)begin
            if(out_last)state<=IDLE;
            else begin output_buffer<=output_buffer>>32;remaining<=remaining-32;end
        end else output_stalls<=output_stalls+1'b1;
        default:state<=IDLE;
        endcase
    end
endmodule
