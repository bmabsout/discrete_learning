from dataclasses import dataclass
from typing import Dict, List, Callable, Tuple
import random

class Node:
    """Represents a node in our computation graph"""
    def __init__(self, op: str, inputs: List['Node'], forward_fn: Callable, backward_fn: Callable):
        self.op = op
        self.inputs = tuple(inputs)  # Make inputs immutable
        self.forward_fn = forward_fn
        self.backward_fn = backward_fn
        self.value = 0  # Use 0/1 integers instead of booleans
        self.sensitivity = 0
        # Nodes compare and hash by identity (Python's default). Comparing by
        # (op, inputs) would make every input node equal to every other one.

class BooleanGraph:
    def __init__(self):
        self.nodes: List[Node] = []
    
    def input(self) -> Node:
        """Create an input node"""
        def fwd(inputs): return inputs[0]
        def bwd(inputs, sens): return [sens]  # Identity derivative
        
        node = Node("input", [], fwd, bwd)
        self.nodes.append(node)
        return node
    
    def AND(self, a: Node, b: Node) -> Node:
        """Boolean AND operation with its derivatives"""
        def fwd(inputs): return inputs[0] & inputs[1]  # Bitwise AND
        def bwd(inputs, sens):
            # ∂(a AND b)/∂a = b
            # ∂(a AND b)/∂b = a
            return [sens & inputs[1], sens & inputs[0]]
        
        node = Node("AND", [a, b], fwd, bwd)
        self.nodes.append(node)
        return node
    
    def OR(self, a: Node, b: Node) -> Node:
        """Boolean OR operation with its derivatives"""
        def fwd(inputs): return inputs[0] | inputs[1]  # Bitwise OR
        def bwd(inputs, sens):
            # ∂(a OR b)/∂a = not b
            # ∂(a OR b)/∂b = not a
            return [sens & (inputs[1] ^ 1), sens & (inputs[0] ^ 1)]
        
        node = Node("OR", [a, b], fwd, bwd)
        self.nodes.append(node)
        return node
    
    def NOT(self, a: Node) -> Node:
        """Boolean NOT operation with its derivative"""
        def fwd(inputs): return not inputs[0]
        def bwd(inputs, sens):
            # ∂(NOT a)/∂a = 1 (always sensitive)
            return [sens]
        
        node = Node("NOT", [a], fwd, bwd)
        self.nodes.append(node)
        return node
    
    def XOR(self, a: Node, b: Node) -> Node:
        """Boolean XOR operation with its derivatives"""
        def fwd(inputs): return inputs[0] ^ inputs[1]  # Bitwise XOR
        def bwd(inputs, sens):
            # ∂(a XOR b)/∂a = 1
            # ∂(a XOR b)/∂b = 1
            # XOR is always sensitive to both inputs
            return [sens, sens]
        
        node = Node("XOR", [a, b], fwd, bwd)
        self.nodes.append(node)
        return node

    def forward(self, input_values: Dict[Node, bool]) -> bool:
        """Forward pass through the graph"""
        for node in self.nodes:
            if node in input_values:
                node.value = input_values[node]
            else:
                input_values_list = [inp.value for inp in node.inputs]
                node.value = node.forward_fn(input_values_list)
        return self.nodes[-1].value

    def backward(self, output_node: Node) -> Dict[Node, bool]:
        """
        For every node, would flipping it flip output_node? Run forward() first.

        A node used once follows the chain rule: AND its consumer's sensitivity
        with the local derivative. A node used several times cannot: XORing its
        paths drops the interaction between them (chain_rule_two_paths in
        bool_diff.v), so a AND a would look insensitive to a. For those nodes we
        flip the value and re-evaluate what is downstream.
        """
        uses: Dict[Node, List[Tuple[Node, int]]] = {node: [] for node in self.nodes}
        for node in self.nodes:
            node.sensitivity = 0
            for position, inp in enumerate(node.inputs):
                uses[inp].append((node, position))

        output_node.sensitivity = 1
        for node in reversed(self.nodes):
            if node is output_node:
                continue
            if len(uses[node]) == 1:
                consumer, position = uses[node][0]
                input_values = [inp.value for inp in consumer.inputs]
                derivatives = consumer.backward_fn(input_values, consumer.sensitivity)
                node.sensitivity = derivatives[position] & 1
            elif uses[node]:
                node.sensitivity = self._flip_changes(node, output_node)

        return {node: node.sensitivity for node in self.nodes if not node.inputs}

    def _flip_changes(self, flipped: Node, output_node: Node) -> int:
        """Flip one node, re-evaluate only what changes, compare the output"""
        changed = {flipped: flipped.value ^ 1}
        for node in self.nodes:
            if any(inp in changed for inp in node.inputs):
                value = node.forward_fn([changed.get(inp, inp.value) for inp in node.inputs])
                if value != node.value:
                    changed[node] = value
        return int(output_node in changed)

class UInt4:
    """4-bit unsigned integer with automatic modulo"""
    def __init__(self, value: int):
        self.value = value & 0xF  # Ensure 4 bits only
    
    def __add__(self, other):
        return UInt4((self.value + other.value) & 0xF)


class UInt2:
    """2-bit unsigned integer as a pair of bools (b₁,b₀) where b₁ is MSB"""
    def __init__(self, b1: bool, b0: bool):
        self.b1 = b1  # MSB
        self.b0 = b0  # LSB
    
    def __add__(self, other: 'UInt2') -> 'UInt2':
        # Implement addition exactly as in Coq
        sum0 = self.b0 ^ other.b0
        carry0 = self.b0 & other.b0
        sum1 = (self.b1 ^ other.b1) ^ carry0
        carry1 = (self.b1 & other.b1) | (carry0 & (self.b1 ^ other.b1))
        return UInt2(sum1, sum0)

    def __repr__(self):
        return f"UInt2({self.b1}, {self.b0})"

def uint2_deriv(f: callable, x: UInt2) -> UInt2:
    """Compute derivative of a UInt2 function at point x"""
    # Derivative wrt each bit, exactly as in Coq
    d0 = bool_deriv(lambda b: f(UInt2(x.b1, b)).b1)
    d1 = bool_deriv(lambda b: f(UInt2(b, x.b0)).b1)
    return UInt2(d1, d0)

def bool_deriv(f: callable) -> bool:
    """Boolean derivative of a function at a point"""
    return f(True) ^ f(False)

# Example usage
def test_boolean_autodiff():
    graph = BooleanGraph()
    
    # Create input nodes
    x1 = graph.input()
    x2 = graph.input()
    
    # Build computation graph: (x1 AND x2) XOR (NOT x1)
    and_node = graph.AND(x1, x2)
    not_node = graph.NOT(x1)
    output = graph.XOR(and_node, not_node)
    
    # Test forward pass
    input_values = {x1: True, x2: False}
    result = graph.forward(input_values)
    print(f"Forward pass result: {result}")
    
    # Test backward pass
    sensitivities = graph.backward(output)
    print("Sensitivities:")
    for node, sens in sensitivities.items():
        print(f"Input node sensitivity: {sens}")

def test_uint2():
    a = UInt2(True, False)   # 2
    b = UInt2(False, True)   # 1
    
    # Test addition
    c = a + b
    print(f"{a} + {b} = {c}")
    
    # Test derivative
    def add_b(x): return x + b
    d = uint2_deriv(add_b, a)
    print(f"Derivative of addition at {a} is {d}")

def test_backward_matches_flips(trials=2000, seed=0):
    """Compare backward() with actually flipping each input, on random circuits"""
    rng = random.Random(seed)
    for _ in range(trials):
        graph = BooleanGraph()
        inputs = [graph.input() for _ in range(4)]
        pool = list(inputs)
        for _ in range(8):
            gate = rng.choice([graph.AND, graph.OR, graph.XOR, graph.NOT])
            args = [rng.choice(pool) for _ in range(1 if gate == graph.NOT else 2)]
            pool.append(gate(*args))
        values = {node: rng.random() < 0.5 for node in inputs}
        result = graph.forward(values)
        sensitivities = graph.backward(graph.nodes[-1])
        for node in inputs:
            flipped = graph.forward({**values, node: not values[node]})
            assert sensitivities[node] == (flipped != result)
    print(f"backward() matches real flips on {trials} random circuits")

if __name__ == "__main__":
    test_boolean_autodiff()
    test_backward_matches_flips()
    test_uint2()
