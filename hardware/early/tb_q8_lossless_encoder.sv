`timescale 1ns/1ps
module tb_q8_lossless_encoder;
    reg clk=0;always #5 clk=~clk;
    reg rst_n=0,start=0,in_valid=0,out_ready=0;
    reg [31:0] in_data=0;
    wire ready,in_ready,valid,last;wire [31:0] data;wire [5:0] bits;
    wire [8:0] total;wire [1:0] mode;wire [15:0] input_stalls,output_stalls;
    q8_lossless_encoder dut(clk,rst_n,start,ready,in_data,in_valid,in_ready,data,bits,last,valid,out_ready,total,mode,input_stalls,output_stalls);
    integer f,rc,cases=0,i,j,pos,timeout,installs,outstalls;
    integer counts[0:3];reg [287:0] raw,expected,observed;reg [8:0] expected_bits;
    reg [31:0] held_data;reg [5:0] held_bits;reg held_last;
    task tick;begin @(posedge clk);#1;end endtask
    task neg;begin @(negedge clk);end endtask
    initial begin
        for(i=0;i<4;i=i+1)counts[i]=0;
        repeat(3)tick();neg();rst_n=1;tick();
        // Abort a partially loaded block and require a clean next transaction.
        neg();start=1;tick();neg();start=0;in_valid=1;in_data=32'hdeadbeef;tick();
        neg();rst_n=0;in_valid=0;tick();neg();rst_n=1;tick();
        if(!ready||valid)$fatal(1,"reset failed");
        f=$fopen("results/lossless_vectors.txt","r");if(!f)$fatal(1,"missing vectors");
        while(!$feof(f))begin
            rc=$fscanf(f,"%h %h %h\n",raw,expected_bits,expected);
            if(rc!=3)$fatal(1,"bad vector %0d",cases);
            neg();start=1;tick();neg();start=0;installs=0;outstalls=0;
            for(i=0;i<9;i=i+1)begin
                for(j=0;j<(cases+i)%3;j=j+1)begin in_valid=0;tick();installs=installs+1;neg();end
                if(!in_ready)$fatal(1,"not ready");in_data=raw[32*i+:32];in_valid=1;tick();neg();
            end
            in_valid=0;timeout=0;
            while(!valid)begin tick();timeout=timeout+1;if(timeout>70)$fatal(1,"timeout");end
            if(total!==expected_bits||input_stalls!==installs)$fatal(1,"length/stall mismatch %0d",cases);
            observed=0;pos=0;
            while(pos<expected_bits)begin
                if(!valid)$fatal(1,"output gap");
                held_data=data;held_bits=bits;held_last=last;
                for(j=0;j<(cases+pos)%4;j=j+1)begin
                    tick();outstalls=outstalls+1;
                    if(!valid||data!==held_data||bits!==held_bits||last!==held_last)$fatal(1,"backpressure failed");
                end
                if(bits==0||bits>32||last!==(pos+bits==expected_bits))$fatal(1,"framing failed");
                observed=observed|({256'b0,data}<<pos);pos=pos+bits;
                neg();out_ready=1;tick();neg();out_ready=0;
            end
            if(observed!==expected||pos!==expected_bits||!ready||valid)$fatal(1,"encoded mismatch case %0d",cases);
            // One wait tick occurs at the first valid edge before the output loop.
            if(output_stalls<outstalls)$fatal(1,"output stall counter failed");
            counts[mode]=counts[mode]+1;cases=cases+1;
        end
        $display("PASS lossless_cases=%0d reset_abort=1 backpressure=1 framing=1 bit_exact_reference=1",cases);
        for(i=0;i<4;i=i+1)$display("MODE %0d cases=%0d",i,counts[i]);
        $finish;
    end
    initial begin #200000000;$fatal(1,"global timeout");end
endmodule
