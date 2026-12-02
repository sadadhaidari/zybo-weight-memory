`timescale 1ns/1ps
module tb_compressed_ram;
    reg clk=0;always #5 clk=~clk;
    reg rst_n=0,enc_start=0,enc_in_valid=0;reg [31:0] enc_in=0;
    wire enc_ready,enc_ir,ev,el,er;wire [31:0] ed;wire [5:0] eb;
    wire [8:0] et;wire [1:0] em;wire [15:0] eis,eos;
    wire [31:0] pd;wire [5:0] pb;wire pe,pv;reg pr=0;
    integer block_index=0,total_cases=0;
    reg dec_start=0,dec_iv=0,dec_or=0;wire dec_ready,dec_ir,dec_ov,dec_error;
    reg [31:0] dec_in=0;reg [5:0] dec_bits=0;wire [31:0] dec_out;wire [3:0] dec_keep;wire dec_last;
    lossless_memory_codec dut(clk,rst_n,enc_start,block_index==total_cases-1,enc_ready,enc_in,enc_in_valid,enc_ir,pd,pb,pe,pv,pr,
        dec_start,total_cases,dec_ready,dec_in,dec_bits,dec_iv,dec_ir,dec_out,dec_keep,dec_last,dec_ov,dec_or,dec_error);
    reg [271:0] original[0:8191];reg [31:0] ram[0:131071];reg [5:0] valid_bits[0:131071];
    reg [287:0] raw,expected;reg [8:0] nb;
    integer f,rc,i,j,wr=0,rd=0,received=0,clock_count=0;
    integer expected_total_bits=0,stored_bits=0,decode_begin=0,output_word=0;
    reg [255:0] reconstructed;
    reg written=0,reading=0;
    task tick;begin @(posedge clk);#1;end endtask
    task neg;begin @(negedge clk);end endtask
    always @(posedge clk)begin
        clock_count<=clock_count+1;
        if(rst_n&&pv&&pr)begin
            ram[wr]<=pd;valid_bits[wr]<=pb;wr<=wr+1;stored_bits<=stored_bits+pb;
            if(pe)written<=1;
        end
        if(rst_n&&dec_iv&&dec_ir)rd<=rd+1;
        if(rst_n&&dec_ov&&dec_or)begin
            if(dec_last)begin
                if(output_word!=8||dec_keep!==4'b0011||dec_out[31:16]!==0||{dec_out[15:0],reconstructed}!==original[received])$fatal(1,"RAM read mismatch block %0d",received);
                received<=received+1;output_word<=0;
            end else begin
                if(dec_keep!==4'b1111||output_word>=8)$fatal(1,"output framing mismatch");
                reconstructed[32*output_word+:32]<=dec_out;output_word<=output_word+1;
            end
        end
        if(rst_n&&dec_error)$fatal(1,"decoder error");
    end
    always @(negedge clk)begin
        pr=(clock_count%5!=0);
        dec_or=(clock_count%7!=0);
        dec_iv=reading&&(rd<wr)&&(clock_count%4!=0);
        if(rd<wr)begin dec_in=ram[rd];dec_bits=valid_bits[rd];end
    end
    initial begin
        f=$fopen("results/lossless_vectors.txt","r");if(!f)$fatal(1,"missing vectors");
        while(!$feof(f))begin
            rc=$fscanf(f,"%h %h %h\n",raw,nb,expected);if(rc!=3)$fatal(1,"bad vector");
            original[total_cases]=raw[271:0];total_cases=total_cases+1;expected_total_bits=expected_total_bits+nb;
        end
        $fclose(f);
        repeat(3)tick();neg();rst_n=1;tick();
        for(block_index=0;block_index<total_cases;block_index=block_index+1)begin
            while(!enc_ready)tick();neg();enc_start=1;tick();neg();enc_start=0;
            raw={16'b0,original[block_index]};
            for(i=0;i<9;i=i+1)begin
                for(j=0;j<(i+block_index)%3;j=j+1)begin enc_in_valid=0;tick();neg();end
                enc_in=raw[32*i+:32];enc_in_valid=1;tick();neg();
            end
            enc_in_valid=0;while(!enc_ready)tick();
        end
        while(!written)tick();
        if(stored_bits!=expected_total_bits||wr!=(expected_total_bits+31)/32)$fatal(1,"RAM padding overhead mismatch");
        neg();dec_start=1;tick();neg();dec_start=0;reading=1;decode_begin=clock_count;
        while(received<total_cases)tick();
        tick();if(!dec_ready||dec_ov)$fatal(1,"decoder completion failed");
        $display("PASS compressed_RAM_blocks=%0d original_bytes=%0d stored_bits=%0d RAM_words=%0d decode_clocks_with_stalls=%0d",received,total_cases*34,stored_bits,wr,clock_count-decode_begin);
        $finish;
    end
    initial begin #400000000;$fatal(1,"global timeout received=%0d rd=%0d wr=%0d",received,rd,wr);end
endmodule
