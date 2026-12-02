// Processor/RAM streaming peripheral prototype, not a DDR controller or CPU.
// A host/DMA supplies GGUF Q8 blocks and passes other file regions unchanged.
module lossless_memory_codec(
    input wire clk,rst_n,
    input wire write_start,write_final_block,output wire write_ready,
    input wire [31:0] weight_data,input wire weight_valid,output wire weight_ready,
    output wire [31:0] ram_write_data,output wire [5:0] ram_write_bits,
    output wire ram_write_end,ram_write_valid,input wire ram_write_ready,
    input wire read_start,input wire [31:0] read_blocks,output wire read_ready,
    input wire [31:0] ram_read_data,input wire [5:0] ram_read_bits,
    input wire ram_read_valid,output wire ram_read_ready,
    output wire [31:0] restored_data,output wire [3:0] restored_keep,
    output wire restored_last,restored_valid,input wire restored_ready,
    output wire error
);
    wire [31:0] encoded_data;wire [5:0] encoded_bits;
    wire encoded_last,encoded_valid,encoded_ready;
    wire [8:0] total;wire [1:0] mode;wire [15:0] istall,ostall;
    reg final_block;
    always @(posedge clk)begin
        if(!rst_n)final_block<=0;
        else if(write_start&&write_ready)final_block<=write_final_block;
    end
    q8_lossless_encoder encoder(clk,rst_n,write_start,write_ready,weight_data,weight_valid,weight_ready,encoded_data,encoded_bits,encoded_last,encoded_valid,encoded_ready,total,mode,istall,ostall);
    bitstream_packer packer(clk,rst_n,encoded_data,encoded_bits,encoded_last&&final_block,encoded_valid,encoded_ready,ram_write_data,ram_write_bits,ram_write_end,ram_write_valid,ram_write_ready);
    wire [271:0] block_data;wire block_valid,block_ready;
    q8_lossless_decoder decoder(clk,rst_n,read_start,read_blocks,read_ready,ram_read_data,ram_read_bits,ram_read_valid,ram_read_ready,block_data,block_valid,block_ready,error);
    reg [3:0] word_index;
    wire [287:0] padded={16'b0,block_data};
    assign restored_data=padded[32*word_index+:32];
    assign restored_keep=(word_index==8)?4'b0011:4'b1111;
    assign restored_last=(word_index==8);
    assign restored_valid=block_valid;
    assign block_ready=restored_ready&&restored_last;
    always @(posedge clk)begin
        if(!rst_n)word_index<=0;
        else if(restored_valid&&restored_ready)begin
            if(restored_last)word_index<=0;else word_index<=word_index+1'b1;
        end
    end
endmodule
