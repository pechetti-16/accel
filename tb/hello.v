module hello;
  reg [7:0] a = 8'd3, b = 8'd4;
  wire [8:0] sum = a + b;
  initial begin
    #1 $display("sum = %d", sum);
    $finish;
  end
endmodule