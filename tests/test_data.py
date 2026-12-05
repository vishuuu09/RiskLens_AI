from risklens.data import generate_synthetic_data,validate_data
def test_synthetic_data_shape_and_quality():
    df=generate_synthetic_data(500,7)
    assert len(df)==500
    assert validate_data(df)["passed"] is True
    assert set(df.default_flag.unique()).issubset({0,1})
