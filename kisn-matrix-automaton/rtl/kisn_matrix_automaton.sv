// ============================================================================
// KISN Matrix-Embedded Automaton — Synthesizable FPGA RTL (SystemVerilog)
// ============================================================================
// Architecture:
//   - Fixed, reusable 3-Layer Q8.8 Signed Fixed-Point MAC + ReLU Engine
//     (D_IN=17 -> D_H1=64 -> D_H2=32 -> D_OUT=13; total 3,725 16-bit weights = ~7.3 KiB BRAM).
//   - ZERO hard-coded if/else automaton rules in silicon: the entire Product Automaton
//     (state transitions, strict-context margin lock, exposure gate, 2-gram boost, and
//     4-channel MoE router domain bias) is stored as opaque orthogonal dense matrices
//     in on-chip BRAM (`w1_q88.mem` .. `b3_q88.mem`).
//   - Rewritable MMIO weight-update port (`cfg_we`, `cfg_bank`, `cfg_addr`, `cfg_wdata`)
//     enables sleep-phase consolidation updates in microseconds with ZERO FPGA resynthesis.
// ============================================================================

`timescale 1ns/1ps

module kisn_matrix_automaton #(
    parameter int D_IN  = 17,
    parameter int D_H1  = 64,
    parameter int D_H2  = 32,
    parameter int D_OUT = 13,
    parameter int N_ST  = 8,
    parameter int N_DOM = 4
) (
    input  logic               clk,
    input  logic               rst_n,

    // Token-step input interface (Q8.8 signed fixed point; 1.0 == 16'sd256)
    input  logic               start_valid,
    input  logic [2:0]         input_class,       // 0..5
    input  logic signed [15:0] margin_q88,
    input  logic signed [15:0] exposure_q88,
    input  logic               ngram_hit,
    input  logic               reset_state,       // reset internal s_reg to s0_rot

    // Live BRAM weight-update port (sleep-phase hot-swap without FPGA resynthesis!)
    //   cfg_bank: 0=W1, 1=b1, 2=W2, 3=b2, 4=W3, 5=b3, 6=s0_rot
    input  logic               cfg_we,
    input  logic [2:0]         cfg_bank,
    input  logic [11:0]        cfg_addr,
    input  logic signed [15:0] cfg_wdata,

    // Outputs
    output logic               busy,
    output logic               done_valid,
    output logic               harq_trigger,
    output logic signed [15:0] harq_score_q88,
    output logic signed [15:0] router_bias_q88 [0:N_DOM-1]
);

    // On-chip BRAM weight memories (~7.3 KiB total -> fits in 2x 36Kb BRAM blocks!)
    (* ram_style = "block" *) logic signed [15:0] mem_w1 [0:D_H1*D_IN-1];
    (* ram_style = "distributed" *) logic signed [15:0] mem_b1 [0:D_H1-1];
    (* ram_style = "block" *) logic signed [15:0] mem_w2 [0:D_H2*D_H1-1];
    (* ram_style = "distributed" *) logic signed [15:0] mem_b2 [0:D_H2-1];
    (* ram_style = "block" *) logic signed [15:0] mem_w3 [0:D_OUT*D_H2-1];
    (* ram_style = "distributed" *) logic signed [15:0] mem_b3 [0:D_OUT-1];
    logic signed [15:0] mem_s0 [0:N_ST-1];

    initial begin
        $readmemh("w1_q88.mem", mem_w1);
        $readmemh("b1_q88.mem", mem_b1);
        $readmemh("w2_q88.mem", mem_w2);
        $readmemh("b2_q88.mem", mem_b2);
        $readmemh("w3_q88.mem", mem_w3);
        $readmemh("b3_q88.mem", mem_b3);
        $readmemh("s0_rot_q88.mem", mem_s0);
    end

    // Internal rotated automaton state & layer activation scratchpads
    logic signed [15:0] s_reg  [0:N_ST-1];
    logic signed [15:0] x_buf  [0:D_IN-1];
    logic signed [15:0] h1_buf [0:D_H1-1];
    logic signed [15:0] h2_buf [0:D_H2-1];
    logic signed [15:0] y_buf  [0:D_OUT-1];

    typedef enum logic [2:0] {
        ST_IDLE = 3'd0,
        ST_L1   = 3'd1,
        ST_L2   = 3'd2,
        ST_L3   = 3'd3,
        ST_DONE = 3'd4
    } fsm_t;

    fsm_t state;
    logic [6:0] row_idx;
    logic [6:0] col_idx;
    logic signed [39:0] mac_acc;  // Q16.16 wide DSP48 accumulator

    // Signed 16-bit saturating clip helper
    function automatic logic signed [15:0] sat16(input logic signed [39:0] val);
        if (val > 40'sd32767)       return 16'sd32767;
        else if (val < -40'sd32768) return -16'sd32768;
        else                        return val[15:0];
    endfunction

    assign busy = (state != ST_IDLE);

    // Host MMIO BRAM write path (available when idle for sleep-phase weight updates)
    always_ff @(posedge clk) begin
        if (cfg_we && state == ST_IDLE) begin
            case (cfg_bank)
                3'd0: mem_w1[cfg_addr] <= cfg_wdata;
                3'd1: mem_b1[cfg_addr[5:0]] <= cfg_wdata;
                3'd2: mem_w2[cfg_addr] <= cfg_wdata;
                3'd3: mem_b2[cfg_addr[4:0]] <= cfg_wdata;
                3'd4: mem_w3[cfg_addr] <= cfg_wdata;
                3'd5: mem_b3[cfg_addr[3:0]] <= cfg_wdata;
                3'd6: mem_s0[cfg_addr[2:0]] <= cfg_wdata;
                default: ;
            endcase
        end
    end

    // Core 3-Layer Sequential DSP48 MAC + ReLU Datapath
    integer i;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state          <= ST_IDLE;
            row_idx        <= '0;
            col_idx        <= '0;
            mac_acc        <= '0;
            done_valid     <= 1'b0;
            harq_trigger   <= 1'b0;
            harq_score_q88 <= '0;
            for (i = 0; i < N_ST; i++)  s_reg[i] <= mem_s0[i];
            for (i = 0; i < N_DOM; i++) router_bias_q88[i] <= '0;
        end else begin
            done_valid <= 1'b0;
            case (state)
                ST_IDLE: begin
                    if (reset_state) begin
                        for (i = 0; i < N_ST; i++) s_reg[i] <= mem_s0[i];
                    end else if (start_valid) begin
                        // Pack x_t = [s_reg(0..7), class_onehot(0..5), margin, exposure, ngram]
                        for (i = 0; i < N_ST; i++) x_buf[i] <= s_reg[i];
                        for (i = 0; i < 6; i++)    x_buf[N_ST + i] <= (input_class == i[2:0]) ? 16'sd256 : 16'sd0;
                        x_buf[14] <= margin_q88;
                        x_buf[15] <= exposure_q88;
                        x_buf[16] <= ngram_hit ? 16'sd256 : 16'sd0;
                        row_idx   <= '0;
                        col_idx   <= '0;
                        mac_acc   <= '0;
                        state     <= ST_L1;
                    end
                end

                ST_L1: begin
                    logic signed [39:0] next_acc;
                    next_acc = mac_acc + ($signed(mem_w1[row_idx * D_IN + col_idx]) * $signed(x_buf[col_idx]));
                    if (col_idx == D_IN - 1) begin
                        logic signed [39:0] pre_relu;
                        pre_relu = (next_acc >>> 8) + $signed(mem_b1[row_idx]);
                        h1_buf[row_idx] <= (pre_relu > 0) ? sat16(pre_relu) : 16'sd0;
                        mac_acc <= '0;
                        col_idx <= '0;
                        if (row_idx == D_H1 - 1) begin
                            row_idx <= '0;
                            state   <= ST_L2;
                        end else begin
                            row_idx <= row_idx + 1'b1;
                        end
                    end else begin
                        mac_acc <= next_acc;
                        col_idx <= col_idx + 1'b1;
                    end
                end

                ST_L2: begin
                    logic signed [39:0] next_acc;
                    next_acc = mac_acc + ($signed(mem_w2[row_idx * D_H1 + col_idx]) * $signed(h1_buf[col_idx]));
                    if (col_idx == D_H1 - 1) begin
                        logic signed [39:0] pre_relu;
                        pre_relu = (next_acc >>> 8) + $signed(mem_b2[row_idx]);
                        h2_buf[row_idx] <= (pre_relu > 0) ? sat16(pre_relu) : 16'sd0;
                        mac_acc <= '0;
                        col_idx <= '0;
                        if (row_idx == D_H2 - 1) begin
                            row_idx <= '0;
                            state   <= ST_L3;
                        end else begin
                            row_idx <= row_idx + 1'b1;
                        end
                    end else begin
                        mac_acc <= next_acc;
                        col_idx <= col_idx + 1'b1;
                    end
                end

                ST_L3: begin
                    logic signed [39:0] next_acc;
                    next_acc = mac_acc + ($signed(mem_w3[row_idx * D_H2 + col_idx]) * $signed(h2_buf[col_idx]));
                    if (col_idx == D_H2 - 1) begin
                        logic signed [39:0] out_q88;
                        out_q88 = (next_acc >>> 8) + $signed(mem_b3[row_idx]);
                        y_buf[row_idx] <= sat16(out_q88);
                        mac_acc <= '0;
                        col_idx <= '0;
                        if (row_idx == D_OUT - 1) begin
                            row_idx <= '0;
                            state   <= ST_DONE;
                        end else begin
                            row_idx <= row_idx + 1'b1;
                        end
                    end else begin
                        mac_acc <= next_acc;
                        col_idx <= col_idx + 1'b1;
                    end
                end

                ST_DONE: begin
                    for (i = 0; i < N_ST; i++)  s_reg[i]           <= y_buf[i];
                    harq_score_q88                             <= y_buf[N_ST];
                    harq_trigger                               <= (y_buf[N_ST] > 16'sd0);
                    for (i = 0; i < N_DOM; i++) router_bias_q88[i] <= y_buf[N_ST + 1 + i];
                    done_valid                                 <= 1'b1;
                    state                                      <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
