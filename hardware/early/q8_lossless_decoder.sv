// Reads a compact continuous bitstream from RAM and restores exact Q8_0 blocks.
// Only a 64-bit input reservoir and one 34-byte output block are required.
module q8_lossless_decoder(
    input wire clk,rst_n,start,input wire [31:0] blocks,
    output wire start_ready,
    input wire [31:0] in_data,input wire [5:0] in_bits,
    input wire in_valid,output wire in_ready,
    output reg [271:0] out_data,output wire out_valid,input wire out_ready,
    output reg error
);
    localparam IDLE=0,HEADER=1,SCALE=2,RAW=3,UNARY=4,REMAINDER=5,OUT=6;
    reg [2:0] state;
    reg [63:0] reservoir;
    reg [6:0] held;
    reg [31:0] blocks_left;
    reg [1:0] mode;
    reg [4:0] index,quotient;
    wire [3:0] k={2'b0,mode}+4'd3;
    wire [7:0] rem_mask=(8'd1<<k)-1'b1;
    wire [8:0] zigzag=({4'b0,quotient}<<k)|(reservoir[7:0]&rem_mask);
    wire [7:0] unzigzag=zigzag[0]?(~zigzag[8:1]):zigzag[8:1];
    assign start_ready=(state==IDLE);
    assign out_valid=(state==OUT);
    assign in_ready=(state!=IDLE&&state!=OUT&&!error&&held<32);
    wire [63:0] input_mask=(64'd1<<in_bits)-1;
    always @(posedge clk)begin
        if(!rst_n)begin
            state<=IDLE;reservoir<=0;held<=0;blocks_left<=0;
            mode<=0;index<=0;quotient<=0;out_data<=0;error<=0;
        end else if(state==IDLE)begin
            if(start)begin
                reservoir<=0;held<=0;blocks_left<=blocks;error<=0;
                if(blocks!=0)state<=HEADER;
            end
        end else if(in_valid&&in_ready)begin
            if(in_bits==0||in_bits>32)begin error<=1;state<=IDLE;end
            else begin
                reservoir<=reservoir|(({32'b0,in_data}&input_mask)<<held);
                held<=held+in_bits;
            end
        end else case(state)
        HEADER:if(held>=2)begin
            mode<=reservoir[1:0];reservoir<=reservoir>>2;held<=held-2;
            index<=0;quotient<=0;out_data<=0;state<=SCALE;
        end
        SCALE:if(held>=16)begin
            out_data[15:0]<=reservoir[15:0];reservoir<=reservoir>>16;held<=held-16;
            state<=(mode==0)?RAW:UNARY;
        end
        RAW:if(held>=8)begin
            out_data[16+8*index+:8]<=reservoir[7:0];reservoir<=reservoir>>8;held<=held-8;
            if(index==31)state<=OUT;else index<=index+1'b1;
        end
        UNARY:if(held>=1)begin
            reservoir<=reservoir>>1;held<=held-1;
            if(reservoir[0])state<=REMAINDER;
            else if(quotient==15)begin error<=1;state<=IDLE;end
            else quotient<=quotient+1'b1;
        end
        REMAINDER:if(held>=k)begin
            if(zigzag>255)begin error<=1;state<=IDLE;end
            else begin
                out_data[16+8*index+:8]<=unzigzag;
                reservoir<=reservoir>>k;held<=held-k;quotient<=0;
                if(index==31)state<=OUT;else begin index<=index+1'b1;state<=UNARY;end
            end
        end
        OUT:if(out_ready)begin
            blocks_left<=blocks_left-1'b1;
            state<=(blocks_left==1)?IDLE:HEADER;
        end
        default:state<=IDLE;
        endcase
    end
endmodule
