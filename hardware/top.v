// One host issues one command at a time. USER1 shifts least significant bit first.
// The host holds each mailbox word stable until the command has reached the core.
module top(input sysclk, output led);
    wire capture, drck, selected, shifting, tdi, update;
    reg [47:0] shift_word;
    reg [31:0] response = 32'h6005bf16;
    BSCANE2 #(.JTAG_CHAIN(1)) tap(
        .CAPTURE(capture), .DRCK(drck), .SEL(selected), .SHIFT(shifting),
        .TDI(tdi), .UPDATE(update), .TDO(shift_word[0]));
    always @(posedge drck)
        if (capture) shift_word <= {16'b0,response};
        else if (shifting) shift_word <= {tdi,shift_word[47:1]};

    reg [47:0] mailbox;
    reg request_toggle = 0;
    always @(posedge update) if (selected) begin
        mailbox <= shift_word;
        request_toggle <= !request_toggle;
    end
    reg [2:0] divider = 0;
    always @(posedge sysclk) divider <= divider + 1'b1;
    wire clk;
    BUFG core_clock(.I(divider[2]),.O(clk));
    (* ASYNC_REG="TRUE" *) reg [2:0] request_sync = 0;
    always @(posedge clk) request_sync <= {request_sync[1:0],request_toggle};
    wire command = request_sync[2] != request_sync[1];
    wire [3:0] op = mailbox[47:44];
    wire [11:0] index = mailbox[43:32];

    reg [511:0] staging, restored;
    reg [7:0] base;
    reg encoder_start = 0, decoder_start = 0;
    wire encoded, decoded, decode_error;
    wire [639:0] packed_bits;
    wire [6:0] packed_bytes;
    wire [511:0] decoded_bits;
    reg [639:0] transfer;
    reg [6:0] length;
    reg raw;
    reg core_reset = 1;
    bf16_encoder enc(clk,core_reset,encoder_start,,staging,base,encoded,1'b1,packed_bits,packed_bytes,);
    bf16_decoder dec(clk,core_reset,decoder_start,,transfer,length,base,decoded,1'b1,decoded_bits,decode_error);

    // One 4 KiB payload bank. Each frame begins on a 32-bit word boundary.
    (* ram_style="block" *) reg [31:0] payload [0:1023];
    reg [9:0] ram_addr;
    reg [31:0] ram_out;
    reg [4:0] word_index;
    localparam IDLE=0, ENCODE=1, STORE=2, READ_ADDR=3, READ_WAIT=4,
               READ_DATA=5, DECODE=6, PEEK_WAIT=7, PEEK_DATA=8;
    reg [3:0] state = IDLE;
    always @(posedge clk) begin
        if (state==STORE) payload[ram_addr] <= transfer[31:0];
        ram_out <= payload[ram_addr];
    end

    // 7 used capacity bits let the interface represent all 85 occupied slots.
    reg [6:0] slots = 0;
    reg [10:0] tail_word = 0;
    reg [31:0] descriptors [0:84];
    wire [31:0] descriptor = descriptors[index[6:0]];
    wire use_raw = packed_bytes >= 64;
    wire [6:0] store_length = use_raw ? 7'd64 : packed_bytes;
    wire [4:0] store_words = (store_length+7'd3)>>2;
    reg [4:0] words_left;
    reg [15:0] cycles, encode_cycles, decode_cycles;
    reg error = 0;
    assign led = slots != 0;

    always @(posedge clk) begin
        core_reset <= 0;
        encoder_start <= 0;
        decoder_start <= 0;
        if (state!=IDLE) cycles <= cycles+1'b1;
        case(state)
        IDLE: if (command) begin
            case(op)
            0: ; // Host clocks out a previous result.
            1: if(index<16) staging[32*index[3:0]+:32] <= mailbox[31:0]; else error<=1;
            2: if(slots<85 && tail_word<1024 && mailbox[31:0]<=241) begin
                base<=mailbox[7:0]; encoder_start<=1; cycles<=0; state<=ENCODE;
            end else error<=1;
            3: if(index<slots) begin
                ram_addr<=descriptor[9:0]; length<=descriptor[16:10];
                base<=descriptor[24:17]; raw<=descriptor[25];
                words_left<=(descriptor[16:10]+7'd3)>>2;
                word_index<=0; cycles<=0; state<=READ_ADDR;
            end else error<=1;
            4: if(index<16) response<=restored[32*index[3:0]+:32]; else error<=1;
            5: if(index<tail_word) begin ram_addr<=index[9:0]; state<=PEEK_WAIT; end else error<=1;
            6: response<={13'd0,error,slots,tail_word};
            7: begin slots<=0; tail_word<=0; error<=0; core_reset<=1; response<=0; end
            8: if(index<slots) response<=descriptor; else error<=1;
            9: response<=encode_cycles;
            10: response<=decode_cycles;
            11: response<=32'h6005bf16;
            default: error<=1;
            endcase
        end
        ENCODE: if(encoded) begin
            if(tail_word+store_words>11'd1024) begin
                error<=1; state<=IDLE;
            end else begin
            transfer<=use_raw ? {128'd0,staging} : packed_bits;
            descriptors[slots]<={6'd0,use_raw,base,store_length,tail_word[9:0]};
            ram_addr<=tail_word[9:0]; tail_word<=tail_word+store_words;
            words_left<=store_words; state<=STORE;
            end
        end
        STORE: begin
            transfer<=transfer>>32; ram_addr<=ram_addr+1'b1; words_left<=words_left-1'b1;
            if(words_left==1) begin slots<=slots+1'b1; encode_cycles<=cycles+1'b1; state<=IDLE; end
        end
        READ_ADDR: state<=READ_WAIT;
        READ_WAIT: state<=READ_DATA;
        READ_DATA: begin
            transfer[32*word_index+:32]<=ram_out;
            ram_addr<=ram_addr+1'b1; words_left<=words_left-1'b1; word_index<=word_index+1'b1;
            if(words_left!=1) state<=READ_WAIT;
            else if(raw) begin
                restored<={ram_out,transfer[479:0]}; decode_cycles<=cycles+1'b1; state<=IDLE;
            end else begin decoder_start<=1; state<=DECODE; end
        end
        DECODE: if(decoded) begin
            restored<=decoded_bits; error<=error|decode_error;
            decode_cycles<=cycles+1'b1; state<=IDLE;
        end
        PEEK_WAIT: state<=PEEK_DATA;
        PEEK_DATA: begin response<=ram_out; state<=IDLE; end
        endcase
    end
endmodule

