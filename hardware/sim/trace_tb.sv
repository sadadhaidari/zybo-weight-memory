`timescale 1ns/1ps
module BUFG(input I, output O); assign O=I; endmodule
module BSCANE2 #(parameter JTAG_CHAIN=1)(output CAPTURE,DRCK,SEL,SHIFT,TDI,UPDATE,input TDO);
 assign {CAPTURE,DRCK,SEL,SHIFT,TDI,UPDATE}=0;
endmodule
module tb;
 reg sysclk=0,valid=0;reg [47:0] host=0;
 wire led;top dut(sysclk,led);
 always #4 sysclk=~sysclk;
 localparam [511:0] bits=512'hbb18bba23cc8bbab3ca63c20b7683c363ccb3cb6b9efbc79bcbebc0f3c61bc8b3da2bbb4bcbbbb07bc803cb2bc56bcb3bc2abb353be63cdc3a623c67bc50bcef;
 localparam [383:0] payload=384'h9eaacca9ccbc1bbccbc96abcc7bbbbcc98a248ab2620e8364b36eff9be8f618b22b4bb878032d6b3aab5665c6267d0ef;
 integer i,wd=0,rd=0,tick=0;
 task send(input [3:0] op,input [11:0] idx,input [31:0] arg);
 begin @(negedge dut.clk);host={op,idx,arg};valid=1;
 @(negedge dut.clk);valid=0;end endtask
 always @(posedge dut.clk) begin
   tick=tick+1;
   if(dut.state!=0) $display("TRACE,%0d,%0d,%0d,%08x,%08x",tick,dut.state,dut.ram_addr,dut.transfer[31:0],dut.ram_out);
   if(dut.state==2)begin
     if(dut.ram_addr!==768+wd || dut.transfer[31:0]!==payload[32*wd+:32])$fatal(1,"bad write");
     wd=wd+1;end
   if(dut.state==5)begin
     if(dut.ram_addr!==768+rd || dut.ram_out!==payload[32*rd+:32])$fatal(1,"bad read");
     rd=rd+1;end
 end
 initial begin
   force dut.mailbox=host;force dut.command=valid;
   repeat(4) @(negedge dut.clk);
   dut.slots=64;dut.tail_word=768;
   for(i=0;i<16;i=i+1)send(1,i,bits[32*i+:32]);
   send(2,0,109);wait(dut.state==0);
   if(dut.descriptors[64]!==32'h00DAC300 || wd!=12 || dut.encode_cycles!==14)$fatal(1,"bad index or write time");
   send(3,64,0);wait(dut.state==0);
   if(rd!=12 || dut.decode_cycles!==27 || dut.restored!==bits || dut.error!==0)$fatal(1,"bad restore");
   for(i=0;i<16;i=i+1)begin send(4,i,0);if(dut.response!==bits[32*i+:32])$fatal(1,"bad host read");end
   $display("PASS 12 writes; 12 reads; 14 write clocks; 27 read clocks; descriptor and all 64 returned bytes match the board record.");$finish;
 end
 initial begin #30000;$fatal(1,"timeout");end
endmodule
