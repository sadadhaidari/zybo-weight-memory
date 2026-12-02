`timescale 1ns/1ps
module tb_fixed_precision_mac;
    logic clk = 0;
    logic rst_n = 0;
    logic start, valid, last;
    logic signed [3:0] weight_hi;
    logic signed [7:0] activation;
    logic signed [31:0] result;
    logic done;

    fixed_precision_mac dut (
        .clk(clk), .rst_n(rst_n), .start(start), .valid(valid), .last(last),
        .weight_hi(weight_hi), .activation(activation),
        .result(result), .done(done)
    );

    always #5 clk = ~clk;

    integer i;
    integer wh [0:7];
    integer xa [0:7];
    integer expected;

    initial begin
        // Reference: sum((weight_hi << 4) * activation) = -1760.
        wh[0]=-3; wh[1]= 2; wh[2]= 1; wh[3]=-1;
        wh[4]= 4; wh[5]=-2; wh[6]= 0; wh[7]= 3;
        xa[0]=12; xa[1]=-7; xa[2]=5; xa[3]=9;
        xa[4]=-4; xa[5]=11; xa[6]=3; xa[7]=-6;
        expected = -1760;

        start=0; valid=0; last=0; weight_hi='0; activation='0;
        // Change the inputs between rising edges, when the DUT is not sampling.
        repeat (3) @(negedge clk);
        rst_n = 1;
        @(negedge clk);

        for (i=0; i<8; i=i+1) begin
            start      = (i==0);
            valid      = 1;
            last       = (i==7);
            weight_hi  = wh[i];
            activation = xa[i];
            @(negedge clk);
        end
        valid=0; start=0; last=0;
        if (!done) begin
            $fatal(1, "Missing done pulse after the last term");
        end
        if ($signed(result) !== expected) begin
            $error("FAIL: result=%0d expected=%0d", $signed(result), expected);
            $fatal;
        end else begin
            $display("PASS: result=%0d", $signed(result));
        end
        $finish;
    end
endmodule
