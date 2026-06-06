from evaluate_rag import score_value


def run_tests():
    cases = [
        ({"m": [0.75]}, "single_element_list"),
        ({"m": [0.2, 0.4]}, "multi_element_list"),
        ({"m": 0.33}, "direct_float"),
        ({"m": []}, "empty_list"),
    ]

    for res, name in cases:
        try:
            out = score_value(res, "m")
            print(f"{name}: {out}")
        except Exception as e:
            print(f"{name}: raised {type(e).__name__}: {e}")


if __name__ == '__main__':
    run_tests()
