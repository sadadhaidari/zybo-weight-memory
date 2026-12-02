`timescale 1ns/1ps
module tb_packed_block_mac;
    reg clk=0;always #5 clk=~clk;
    reg rst_n=0,start=0,act_we=0,in_valid=0,out_ready=0;
    reg [1:0] format=0;
    reg [5:0] act_addr=0;reg signed [7:0] act_data=0;reg [31:0] in_data=0;
    wire ready4,ready8,ir4,ir8,ov4,ov8,err4,err8;
    wire signed [23:0] dot4,dot8;wire signed [63:0] scaled4,scaled8;
    wire [15:0] cc4,cc8,st4,st8;wire [7:0] words4,words8;
    packed_block_mac #(.SLICE_BITS(4)) d4(clk,rst_n,start,format,ready4,act_we,act_addr,act_data,in_data,in_valid,ir4,ov4,out_ready,dot4,scaled4,err4,cc4,st4,words4);
    packed_block_mac #(.SLICE_BITS(8)) d8(clk,rst_n,start,format,ready8,act_we,act_addr,act_data,in_data,in_valid,ir8,ov8,out_ready,dot8,scaled8,err8,cc8,st8,words8);
    integer f,rc,cases=0,i,j,fmt,words,n,stalls,limit;
    integer counts[0:2];integer cycles4[0:2];integer cycles8[0:2];
    reg [287:0] packed_bits;reg [511:0] activation_bits;
    reg signed [23:0] expected_dot;reg signed [63:0] expected_scaled;
    task tick;begin @(posedge clk);#1;end endtask
    task neg;begin @(negedge clk);end endtask
    initial begin
        for(i=0;i<3;i=i+1)begin counts[i]=0;cycles4[i]=0;cycles8[i]=0;end
        repeat(3)tick();neg();rst_n=1;tick();
        // Reset in the middle of a transaction must cancel it.
        neg();start=1;format=0;tick();neg();start=0;in_valid=1;in_data=0;tick();
        neg();rst_n=0;in_valid=0;tick();neg();rst_n=1;tick();
        if(!ready4||!ready8||ov4||ov8)$fatal(1,"reset abort failed");
        // Invalid descriptor is rejected without reading data.
        neg();start=1;format=3;tick();neg();start=0;tick();
        if(!ov4||!ov8||!err4||!err8)$fatal(1,"invalid format accepted");
        neg();out_ready=1;tick();neg();out_ready=0;
        f=$fopen("results/vectors.txt","r");if(!f)$fatal(1,"vectors missing");
        while(!$feof(f))begin
            rc=$fscanf(f,"%h %h %h %h %h\n",fmt,packed_bits,activation_bits,expected_dot,expected_scaled);
            if(rc!=5)$fatal(1,"bad vector %0d",cases);
            n=(fmt==2)?64:32;words=(fmt==1)?9:5;stalls=0;
            for(i=0;i<n;i=i+1)begin
                neg();act_we=1;act_addr=i;act_data=activation_bits[8*i+:8];tick();
            end
            neg();act_we=0;format=fmt;start=1;tick();neg();start=0;
            for(i=0;i<words;i=i+1)begin
                for(j=0;j<(cases+i)%3;j=j+1)begin in_valid=0;tick();stalls=stalls+1;neg();end
                if(!ir4||!ir8)$fatal(1,"input ready lost");
                in_data=packed_bits[32*i+:32];in_valid=1;tick();neg();
            end
            in_valid=0;limit=0;
            while(!(ov4&&ov8))begin tick();limit=limit+1;if(limit>70)$fatal(1,"timeout");end
            if(err4||err8||dot4!==expected_dot||dot8!==expected_dot||scaled4!==expected_scaled||scaled8!==expected_scaled)
                $fatal(1,"case %0d fmt %0d dot %0d/%0d expected %0d scaled %0d/%0d expected %0d",cases,fmt,dot4,dot8,expected_dot,scaled4,scaled8,expected_scaled);
            if(cc4!==((fmt==1||fmt==2)?64:32)||cc8!==n||words4!==words||words8!==words||st4!==stalls||st8!==stalls)$fatal(1,"counters failed case %0d",cases);
            // Output must remain stable until accepted.
            repeat(3)begin tick();if(!ov4||!ov8||scaled4!==expected_scaled||scaled8!==expected_scaled)$fatal(1,"backpressure failed");end
            counts[fmt]=counts[fmt]+1;cycles4[fmt]=cycles4[fmt]+cc4;cycles8[fmt]=cycles8[fmt]+cc8;
            neg();out_ready=1;tick();neg();out_ready=0;
            if(ov4||ov8||!ready4||!ready8)$fatal(1,"output handshake failed");
            cases=cases+1;
        end
        $fclose(f);
        $display("PASS cases=%0d dot_and_scale_checks=%0d reset_abort=1 invalid_format=1 backpressure=1",cases,4*cases);
        for(i=0;i<3;i=i+1)$display("FORMAT %0d cases=%0d narrow_mac_cycles=%0d wide_mac_cycles=%0d",i,counts[i],cycles4[i],cycles8[i]);
        $finish;
    end
    initial begin #200000000;$fatal(1,"global timeout");end
endmodule
