"""Web page for the predictor: streamlit run src/app.py"""
import contextlib
import io

import streamlit as st

import features
import predict

st.title("Both teams to score")
st.caption("Rough estimates. In testing they were barely better than the league average.")

upload = st.file_uploader("Upload a fixtures CSV", type="csv")
text = st.text_area("Or paste fixtures", "Date,HomeTeam,AwayTeam\n", height=200)

if st.button("Predict", type="primary"):
    history = features.load_matches()
    st.write(f"Results up to {history.Date.max():%d/%m/%Y}")
    if upload:
        upload.seek(0)
    messages = io.StringIO()
    try:
        with contextlib.redirect_stdout(messages):
            fixtures = predict.read_fixtures(upload or io.StringIO(text), history)
        out, average, _ = predict.run(history, fixtures)
    except (ValueError, FileNotFoundError) as e:
        st.error(str(e))
        st.stop()
    if messages.getvalue():
        st.warning(messages.getvalue())

    shown = out.copy()
    shown["Date"] = shown.Date.dt.strftime("%d/%m/%Y")
    for c in ["P_both", "P_one", "P_neither", "P_btts_no"]:
        shown[c] = shown[c].map("{:.1%}".format)
    shown["P_both_vs_average"] = (out.P_both_vs_average * 100).map("{:+.1f} pts".format)
    st.dataframe(shown, hide_index=True)
    st.write(f"Average rate of both teams scoring: {average:.1%}")
    st.download_button("Download CSV", out.to_csv(index=False), "predictions.csv")