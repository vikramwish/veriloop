"""General-capability instruction replay pool & 36-item held-out forgetting benchmark (0.0% overlap)."""

from __future__ import annotations

from typing import Any


def build_general_replay_pool() -> list[dict[str, Any]]:
    """24 diverse general-reasoning SFT examples (Math, Python code, STEM QA) for 20% replay mixing."""
    items: list[dict[str, Any]] = [
        # --- 8 Math Word Problems (GSM8K-style, distinct scenarios) ---
        {
            "id": "rep_math_01",
            "category": "math",
            "prompt": "A bakery packs 14 croissants per tray. Morning staff bake 6 trays and sell 59 croissants before noon. How many croissants remain unsold? End with #### <number>.",
            "completion": "<think>Total baked = 14 * 6 = 84. Unsold = 84 - 59 = 25.</think>\n#### 25",
        },
        {
            "id": "rep_math_02",
            "category": "math",
            "prompt": "Three fiber spools measure 45 meters, 68 meters, and 37 meters. Technicians splice them and cut 5 equal patch cables using all fiber. What length in meters is each patch cable? End with #### <number>.",
            "completion": "<think>Total length = 45 + 68 + 37 = 150 meters. Divide by 5 cables: 150 / 5 = 30.</think>\n#### 30",
        },
        {
            "id": "rep_math_03",
            "category": "math",
            "prompt": "An orchard harvests 120 apples on Monday, twice that quantity on Tuesday, and 45 fewer on Wednesday than Monday. Compute the three-day harvest total. End with #### <number>.",
            "completion": "<think>Monday = 120. Tuesday = 240. Wednesday = 120 - 45 = 75. Sum = 120 + 240 + 75 = 435.</think>\n#### 435",
        },
        {
            "id": "rep_math_04",
            "category": "math",
            "prompt": "Museum tickets cost $18 for adults and $11 for students. A group of 4 adults and 7 students pays with two $100 bills. How much change in dollars do they receive? End with #### <number>.",
            "completion": "<think>Cost = 4*18 + 7*11 = 72 + 77 = 149. Change = 200 - 149 = 51.</think>\n#### 51",
        },
        {
            "id": "rep_math_05",
            "category": "math",
            "prompt": "A cyclist rides 24 km/h for 3 hours, rests, then rides 18 km/h for 2 hours. Find the total distance traveled in kilometers. End with #### <number>.",
            "completion": "<think>First leg = 72 km. Second leg = 36 km. Total = 108 km.</think>\n#### 108",
        },
        {
            "id": "rep_math_06",
            "category": "math",
            "prompt": "Warehouse shelves hold 32 cartons each. Workers fill 9 shelves completely and place 17 cartons on a tenth shelf. How many cartons are stored altogether? End with #### <number>.",
            "completion": "<think>32 * 9 = 288. Plus 17 = 305.</think>\n#### 305",
        },
        {
            "id": "rep_math_07",
            "category": "math",
            "prompt": "A 480-liter cistern leaks 15 liters hourly for 8 hours before a pump adds 95 liters. What volume in liters is inside afterward? End with #### <number>.",
            "completion": "<think>Leaked = 15 * 8 = 120. Remaining = 360. After adding 95 = 455.</think>\n#### 455",
        },
        {
            "id": "rep_math_08",
            "category": "math",
            "prompt": "Fourteen notebooks cost $4 each and six pens cost $3 each. Apply a $10 coupon to the cart. What is the final bill in dollars? End with #### <number>.",
            "completion": "<think>Notebooks = 56, pens = 18, subtotal = 74, minus 10 = 64.</think>\n#### 64",
        },
        # --- 8 Python Function Tasks (HumanEval-style, distinct helpers) ---
        {
            "id": "rep_code_01",
            "category": "code",
            "prompt": "Write Python function `sum_even_squares(nums: list[int]) -> int` returning the sum of squares of even integers in `nums`. Return fenced Python code.",
            "completion": "```python\ndef sum_even_squares(nums: list[int]) -> int:\n    return sum(x * x for x in nums if x % 2 == 0)\n```",
        },
        {
            "id": "rep_code_02",
            "category": "code",
            "prompt": "Implement `invert_unique_map(d: dict[str, int]) -> dict[int, str]` swapping keys and values. Return fenced Python code.",
            "completion": "```python\ndef invert_unique_map(d: dict[str, int]) -> dict[int, str]:\n    return {v: k for k, v in d.items()}\n```",
        },
        {
            "id": "rep_code_03",
            "category": "code",
            "prompt": "Implement `count_vowels_ascii(s: str) -> int` counting English vowels a, e, i, o, u case-insensitively. Return fenced Python code.",
            "completion": "```python\ndef count_vowels_ascii(s: str) -> int:\n    return sum(1 for ch in s.lower() if ch in 'aeiou')\n```",
        },
        {
            "id": "rep_code_04",
            "category": "code",
            "prompt": "Implement `running_max(values: list[int]) -> list[int]` returning prefix maxima for a list of integers. Return fenced Python code.",
            "completion": "```python\ndef running_max(values: list[int]) -> list[int]:\n    out: list[int] = []\n    cur = None\n    for v in values:\n        cur = v if cur is None or v > cur else cur\n        out.append(cur)\n    return out\n```",
        },
        {
            "id": "rep_code_05",
            "category": "code",
            "prompt": "Implement `dedup_preserve_order(seq: list[str]) -> list[str]` keeping first occurrences only. Return fenced Python code.",
            "completion": "```python\ndef dedup_preserve_order(seq: list[str]) -> list[str]:\n    return list(dict.fromkeys(seq))\n```",
        },
        {
            "id": "rep_code_06",
            "category": "code",
            "prompt": "Implement `dot_product(a: list[int], b: list[int]) -> int` computing elementwise inner product of equal-length vectors. Return fenced Python code.",
            "completion": "```python\ndef dot_product(a: list[int], b: list[int]) -> int:\n    return sum(x * y for x, y in zip(a, b))\n```",
        },
        {
            "id": "rep_code_07",
            "category": "code",
            "prompt": "Implement `is_palindrome_alnum(text: str) -> bool` checking alphanumeric palindrome symmetry ignoring case. Return fenced Python code.",
            "completion": "```python\ndef is_palindrome_alnum(text: str) -> bool:\n    cleaned = [c.lower() for c in text if c.isalnum()]\n    return cleaned == cleaned[::-1]\n```",
        },
        {
            "id": "rep_code_08",
            "category": "code",
            "prompt": "Implement `chunk_list(items: list[int], size: int) -> list[list[int]]` splitting `items` into contiguous sublists of length `size`. Return fenced Python code.",
            "completion": "```python\ndef chunk_list(items: list[int], size: int) -> list[list[int]]:\n    return [items[i:i + size] for i in range(0, len(items), size)]\n```",
        },
        # --- 8 STEM Multiple-Choice QA (MMLU-style) ---
        {
            "id": "rep_mmlu_01",
            "category": "mmlu",
            "prompt": "Which asymptotic bound describes binary search over a sorted array of N elements?\n(A) O(N)\n(B) O(log N)\n(C) O(N log N)\n(D) O(1)\nReply with Answer: <letter>.",
            "completion": "<think>Halving the search interval each comparison takes logarithmic steps.</think>\nAnswer: B",
        },
        {
            "id": "rep_mmlu_02",
            "category": "mmlu",
            "prompt": "In classical thermodynamics, an adiabatic process transfers zero of which quantity across the system boundary?\n(A) Work\n(B) Heat\n(C) Entropy generation\n(D) Pressure\nReply with Answer: <letter>.",
            "completion": "<think>Adiabatic means Q = 0 (zero heat transfer).</think>\nAnswer: B",
        },
        {
            "id": "rep_mmlu_03",
            "category": "mmlu",
            "prompt": "Which HTTP method is defined by RFC 9110 as both safe and idempotent?\n(A) POST\n(B) PATCH\n(C) GET\n(D) DELETE\nReply with Answer: <letter>.",
            "completion": "<think>GET is read-only (safe) and idempotent; DELETE is idempotent but not safe.</think>\nAnswer: C",
        },
        {
            "id": "rep_mmlu_04",
            "category": "mmlu",
            "prompt": "What is the determinant of a 2x2 matrix [[3, 5], [2, 4]]?\n(A) 2\n(B) -2\n(C) 22\n(D) 12\nReply with Answer: <letter>.",
            "completion": "<think>ad - bc = 3*4 - 5*2 = 12 - 10 = 2.</think>\nAnswer: A",
        },
        {
            "id": "rep_mmlu_05",
            "category": "mmlu",
            "prompt": "Which cellular organelle synthesizes ATP through oxidative phosphorylation in eukaryotes?\n(A) Golgi apparatus\n(B) Lysosome\n(C) Mitochondrion\n(D) Peroxisome\nReply with Answer: <letter>.",
            "completion": "<think>Mitochondria host the electron transport chain and ATP synthase.</think>\nAnswer: C",
        },
        {
            "id": "rep_mmlu_06",
            "category": "mmlu",
            "prompt": "Under IEEE 754 binary64 floating point, how many bits represent the biased exponent?\n(A) 8\n(B) 11\n(C) 15\n(D) 52\nReply with Answer: <letter>.",
            "completion": "<think>64-bit IEEE float uses 1 sign bit, 11 exponent bits, and 52 fraction bits.</think>\nAnswer: B",
        },
        {
            "id": "rep_mmlu_07",
            "category": "mmlu",
            "prompt": "Which sorting algorithm guarantees O(N log N) worst-case comparisons on arbitrary inputs?\n(A) Insertion sort\n(B) Merge sort\n(C) Naive quicksort\n(D) Bubble sort\nReply with Answer: <letter>.",
            "completion": "<think>Merge sort recurrence T(N)=2T(N/2)+O(N) guarantees O(N log N) worst case.</think>\nAnswer: B",
        },
        {
            "id": "rep_mmlu_08",
            "category": "mmlu",
            "prompt": "By Ohm's law, doubling resistance at constant voltage changes steady-state current by what factor?\n(A) Halved\n(B) Doubled\n(C) Quadrupled\n(D) Unchanged\nReply with Answer: <letter>.",
            "completion": "<think>I = V / R; doubling R divides current by 2.</think>\nAnswer: A",
        },
    ]
    return items


def build_general_eval_slice() -> list[dict[str, Any]]:
    """36-item strictly held-out general capability slice (12 Math + 12 Code + 12 MMLU; 0% overlap)."""
    math_items = [
        {
            "id": "eval_math_01",
            "category": "math",
            "prompt": "Calculate: A server cluster consumes 9 kilowatts hourly for 7 hours, then drops to 4 kilowatts hourly for 5 hours. Give total kilowatt-hours after ####.",
            "answer": "83",
        },
        {
            "id": "eval_math_02",
            "category": "math",
            "prompt": "Calculate: Maya has 96 marbles, gives one-third to Leo, and buys 19 new marbles. Give her final marble count after ####.",
            "answer": "83",
        },
        {
            "id": "eval_math_03",
            "category": "math",
            "prompt": "Calculate: Seven crates weigh 28 kg apiece, and an empty pallet weighs 14 kg. Give combined weight in kg after ####.",
            "answer": "210",
        },
        {
            "id": "eval_math_04",
            "category": "math",
            "prompt": "Calculate: A theater sells 42 balcony seats at $15 and 30 orchestra seats at $25. Give gross revenue in dollars after ####.",
            "answer": "1380",
        },
        {
            "id": "eval_math_05",
            "category": "math",
            "prompt": "Calculate: Printers output 36 pages every minute. How many pages print during 15 minutes minus 40 spoiled sheets? Give number after ####.",
            "answer": "500",
        },
        {
            "id": "eval_math_06",
            "category": "math",
            "prompt": "Calculate: Five identical resistors in series total 135 ohms. If two are bypassed, how many ohms remain active? Give number after ####.",
            "answer": "81",
        },
        {
            "id": "eval_math_07",
            "category": "math",
            "prompt": "Calculate: A train covers 165 km in 3 hours, then maintains that exact speed for 5 additional hours. Give total km covered across all 8 hours after ####.",
            "answer": "440",
        },
        {
            "id": "eval_math_08",
            "category": "math",
            "prompt": "Calculate: Lab technicians prepare 18 racks holding 24 vials each, discarding 27 cracked vials. Give intact vial count after ####.",
            "answer": "405",
        },
        {
            "id": "eval_math_09",
            "category": "math",
            "prompt": "Calculate: Rectangular garden dimensions are 16 meters by 9 meters. Fencing costs $7 per perimeter meter. Give fencing cost in dollars after ####.",
            "answer": "350",
        },
        {
            "id": "eval_math_10",
            "category": "math",
            "prompt": "Calculate: An account starts at $620, deposits $85 monthly across 4 months, and withdraws $140 once. Give ending balance in dollars after ####.",
            "answer": "820",
        },
        {
            "id": "eval_math_11",
            "category": "math",
            "prompt": "Calculate: Cargo drones lift 12 parcels per trip across 11 trips, leaving 18 parcels waiting on the dock. Give original parcel count on the dock after ####.",
            "answer": "150",
        },
        {
            "id": "eval_math_12",
            "category": "math",
            "prompt": "Calculate: Eight team members contribute $22 each toward lab sensors, and university grant funds match twice the pooled amount. Give combined budget in dollars after ####.",
            "answer": "528",
        },
    ]

    code_items = [
        {
            "id": "eval_code_01",
            "category": "code",
            "prompt": "Provide Python code defining `clamp_int(val: int, lo: int, hi: int) -> int` bounding `val` into `[lo, hi]`.",
            "entry_point": "clamp_int",
            "visible_tests": ["assert clamp_int(4, 0, 10) == 4", "assert clamp_int(-3, 0, 10) == 0"],
            "hidden_tests": ["assert clamp_int(99, -5, 12) == 12", "assert clamp_int(7, 7, 7) == 7"],
        },
        {
            "id": "eval_code_02",
            "category": "code",
            "prompt": "Provide Python code defining `factorial_iter(n: int) -> int` returning `n!` for non-negative integer `n`.",
            "entry_point": "factorial_iter",
            "visible_tests": ["assert factorial_iter(0) == 1", "assert factorial_iter(4) == 24"],
            "hidden_tests": ["assert factorial_iter(1) == 1", "assert factorial_iter(6) == 720"],
        },
        {
            "id": "eval_code_03",
            "category": "code",
            "prompt": "Provide Python code defining `second_largest(xs: list[int]) -> int` returning the second distinct largest integer in `xs`.",
            "entry_point": "second_largest",
            "visible_tests": [
                "assert second_largest([1, 5, 3]) == 3",
                "assert second_largest([9, 9, 4]) == 4",
            ],
            "hidden_tests": [
                "assert second_largest([-10, -2, -5]) == -5",
                "assert second_largest([2, 100]) == 2",
            ],
        },
        {
            "id": "eval_code_04",
            "category": "code",
            "prompt": "Provide Python code defining `rotate_left(arr: list[int], k: int) -> list[int]` cyclically shifting `arr` left by `k` positions.",
            "entry_point": "rotate_left",
            "visible_tests": ["assert rotate_left([1, 2, 3, 4], 1) == [2, 3, 4, 1]"],
            "hidden_tests": [
                "assert rotate_left([1, 2, 3], 5) == [3, 1, 2]",
                "assert rotate_left([], 3) == []",
            ],
        },
        {
            "id": "eval_code_05",
            "category": "code",
            "prompt": "Provide Python code defining `hamming_str(a: str, b: str) -> int` counting mismatched character positions between equal-length strings.",
            "entry_point": "hamming_str",
            "visible_tests": ["assert hamming_str('karolin', 'kathrin') == 3"],
            "hidden_tests": [
                "assert hamming_str('0000', '1111') == 4",
                "assert hamming_str('abc', 'abc') == 0",
            ],
        },
        {
            "id": "eval_code_06",
            "category": "code",
            "prompt": "Provide Python code defining `flatten_pairs(pairs: list[tuple[int, int]]) -> list[int]` unpacking 2-tuples in order.",
            "entry_point": "flatten_pairs",
            "visible_tests": ["assert flatten_pairs([(1, 2), (3, 4)]) == [1, 2, 3, 4]"],
            "hidden_tests": ["assert flatten_pairs([]) == []", "assert flatten_pairs([(9, -1)]) == [9, -1]"],
        },
        {
            "id": "eval_code_07",
            "category": "code",
            "prompt": "Provide Python code defining `gcd_pair(a: int, b: int) -> int` returning the positive greatest common divisor.",
            "entry_point": "gcd_pair",
            "visible_tests": ["assert gcd_pair(48, 18) == 6"],
            "hidden_tests": ["assert gcd_pair(17, 13) == 1", "assert gcd_pair(0, 9) == 9"],
        },
        {
            "id": "eval_code_08",
            "category": "code",
            "prompt": "Provide Python code defining `count_set_bits(n: int) -> int` returning binary popcount for non-negative `n`.",
            "entry_point": "count_set_bits",
            "visible_tests": ["assert count_set_bits(7) == 3", "assert count_set_bits(0) == 0"],
            "hidden_tests": ["assert count_set_bits(1024) == 1", "assert count_set_bits(255) == 8"],
        },
        {
            "id": "eval_code_09",
            "category": "code",
            "prompt": "Provide Python code defining `merge_sorted(a: list[int], b: list[int]) -> list[int]` merging two ascending lists into ascending order.",
            "entry_point": "merge_sorted",
            "visible_tests": ["assert merge_sorted([1, 4], [2, 3]) == [1, 2, 3, 4]"],
            "hidden_tests": [
                "assert merge_sorted([], [5]) == [5]",
                "assert merge_sorted([-3, 0], [-2, 8]) == [-3, -2, 0, 8]",
            ],
        },
        {
            "id": "eval_code_10",
            "category": "code",
            "prompt": "Provide Python code defining `is_prime_int(n: int) -> bool` returning whether integer `n` is prime.",
            "entry_point": "is_prime_int",
            "visible_tests": ["assert is_prime_int(2) is True", "assert is_prime_int(9) is False"],
            "hidden_tests": [
                "assert is_prime_int(1) is False",
                "assert is_prime_int(97) is True",
                "assert is_prime_int(-7) is False",
            ],
        },
        {
            "id": "eval_code_11",
            "category": "code",
            "prompt": "Provide Python code defining `longest_word_len(sentence: str) -> int` returning maximum whitespace-delimited token length (`0` if blank).",
            "entry_point": "longest_word_len",
            "visible_tests": ["assert longest_word_len('alpha beta gamma') == 5"],
            "hidden_tests": [
                "assert longest_word_len('   ') == 0",
                "assert longest_word_len('oscilloscope') == 12",
            ],
        },
        {
            "id": "eval_code_12",
            "category": "code",
            "prompt": "Provide Python code defining `transpose_rect(mat: list[list[int]]) -> list[list[int]]` transposing a non-empty rectangular matrix.",
            "entry_point": "transpose_rect",
            "visible_tests": ["assert transpose_rect([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]"],
            "hidden_tests": [
                "assert transpose_rect([[9]]) == [[9]]",
                "assert transpose_rect([[1], [2]]) == [[1, 2]]",
            ],
        },
    ]

    mmlu_items = [
        {
            "id": "eval_mmlu_01",
            "category": "mmlu",
            "prompt": "Multiple choice: Which data structure backs Dijkstra's shortest-path priority relaxations in O((V + E) log V) time?\n[A] Stack\n[B] Min-heap\n[C] Hash set\n[D] Doubly linked list\nState Choice: <letter>.",
            "answer": "B",
        },
        {
            "id": "eval_mmlu_02",
            "category": "mmlu",
            "prompt": "Multiple choice: What is the rank of a 4x4 identity matrix minus a rank-1 outer product u u^T where ||u||_2 = 1?\n[A] 1\n[B] 2\n[C] 3\n[D] 4\nState Choice: <letter>.",
            "answer": "C",
        },
        {
            "id": "eval_mmlu_03",
            "category": "mmlu",
            "prompt": "Multiple choice: In TCP congestion control, receiving three duplicate ACKs triggers which mechanism?\n[A] ARP broadcast\n[B] Fast retransmit\n[C] DNS recursion\n[D] TLS handshake\nState Choice: <letter>.",
            "answer": "B",
        },
        {
            "id": "eval_mmlu_04",
            "category": "mmlu",
            "prompt": "Multiple choice: Kullback-Leibler divergence D_KL(P || Q) between discrete distributions satisfies which property?\n[A] Symmetric for all P, Q\n[B] Non-negative and zero iff P = Q\n[C] Satisfies triangle inequality\n[D] Bounded above by 1 bit\nState Choice: <letter>.",
            "answer": "B",
        },
        {
            "id": "eval_mmlu_05",
            "category": "mmlu",
            "prompt": "Multiple choice: Which SQL isolation anomaly occurs when a transaction re-reads a row and observes modifications committed by another transaction?\n[A] Non-repeatable read\n[B] Deadlock cycle\n[C] Foreign key cascade\n[D] Checksum tear\nState Choice: <letter>.",
            "answer": "A",
        },
        {
            "id": "eval_mmlu_06",
            "category": "mmlu",
            "prompt": "Multiple choice: According to Faraday's law of induction, electromotive force around a closed loop equals the negative time derivative of what?\n[A] Electric charge\n[B] Magnetic flux\n[C] Thermal conductivity\n[D] Capacitance\nState Choice: <letter>.",
            "answer": "B",
        },
        {
            "id": "eval_mmlu_07",
            "category": "mmlu",
            "prompt": "Multiple choice: Which POSIX signal cannot be caught or ignored by a userspace signal handler?\n[A] SIGTERM\n[B] SIGHUP\n[C] SIGKILL\n[D] SIGINT\nState Choice: <letter>.",
            "answer": "C",
        },
        {
            "id": "eval_mmlu_08",
            "category": "mmlu",
            "prompt": "Multiple choice: For a fair six-sided die rolled twice independently, what is the probability that the sum equals 7?\n[A] 1/12\n[B] 1/6\n[C] 5/36\n[D] 7/36\nState Choice: <letter>.",
            "answer": "B",
        },
        {
            "id": "eval_mmlu_09",
            "category": "mmlu",
            "prompt": "Multiple choice: In transformer self-attention with head dimension d_k, scaling dot products by 1/sqrt(d_k) primarily prevents what?\n[A] Softmax saturation and vanishing gradients\n[B] Vocabulary hash collisions\n[C] Positional index overflow\n[D] Disk checkpoint corruption\nState Choice: <letter>.",
            "answer": "A",
        },
        {
            "id": "eval_mmlu_10",
            "category": "mmlu",
            "prompt": "Multiple choice: Which enzyme synthesizes RNA primers during chromosomal DNA replication?\n[A] DNA ligase\n[B] Primase\n[C] Catalase\n[D] Pepsin\nState Choice: <letter>.",
            "answer": "B",
        },
        {
            "id": "eval_mmlu_11",
            "category": "mmlu",
            "prompt": "Multiple choice: Low-Rank Adaptation (LoRA) freezes pretrained matrix W in R^(d x k) and parameterizes update Delta W using rank r << min(d, k) as:\n[A] Elementwise Hadamard mask\n[B] Product B A with B in R^(d x r) and A in R^(r x k)\n[C] Diagonal Kronecker shift\n[D] Full Cholesky factor\nState Choice: <letter>.",
            "answer": "B",
        },
        {
            "id": "eval_mmlu_12",
            "category": "mmlu",
            "prompt": "Multiple choice: By Nyquist-Shannon sampling theorem, reconstructing a baseband signal bandlimited to B Hz requires sampling strictly above:\n[A] B / 2 Hz\n[B] B Hz\n[C] 2B Hz\n[D] 4B^2 Hz\nState Choice: <letter>.",
            "answer": "C",
        },
    ]

    return math_items + code_items + mmlu_items
