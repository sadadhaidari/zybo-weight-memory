// Joins valid bits across blocks; no per-block padding is stored in RAM.
module bitstream_packer(
    input wire clk,rst_n,
    input wire [31:0] in_data,input wire [5:0] in_bits,
    input wire in_end,in_valid,output wire in_ready,
    output wire [31:0] out_data,output wire [5:0] out_bits,
    output wire out_end,out_valid,input wire out_ready
);
    reg [63:0] buffer;
    reg [6:0] held;
    reg ending;
    assign out_valid=(held>=32)||(ending&&held!=0);
    assign in_ready=!out_valid&&!ending;
    assign out_data=buffer[31:0];
    assign out_bits=(held>=32)?6'd32:held[5:0];
    assign out_end=ending&&(held<=32);
    wire [63:0] mask=(64'd1<<in_bits)-1;
    always @(posedge clk)begin
        if(!rst_n)begin buffer<=0;held<=0;ending<=0;end
        else if(out_valid&&out_ready)begin
            if(out_end)begin buffer<=0;held<=0;ending<=0;end
            else begin buffer<=buffer>>32;held<=held-32;end
        end else if(in_valid&&in_ready)begin
            buffer<=buffer|(({32'b0,in_data}&mask)<<held);
            held<=held+in_bits;ending<=in_end;
        end
    end
endmodule
