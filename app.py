"""Streamlit host for the animated HeartSense interface."""
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from engine import handle

st.set_page_config(page_title="HeartSense AI", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
.stApp {background:#02090c} header[data-testid="stHeader"],footer{display:none}
.block-container{padding:0!important;max-width:none!important}
iframe[title*="heartsense"]{height:100dvh !important;display:block}
</style>""", unsafe_allow_html=True)
ui = components.declare_component("heartsense", path=str(Path(__file__).parent / "ui"))
previous = st.session_state.get("reply", {})
request = ui(reply=previous, key="dashboard", default=None)
if request and request["id"] != previous.get("id"):
    reply = {"id": request["id"]}
    try:
        reply["result"] = handle(request)
    except ValueError as exc:
        reply["error"] = str(exc) if str(exc).startswith(("Check ", "Supply ")) else "Invalid file or values. Check the template."
    except Exception:
        reply["error"] = "Unable to process this request. Check the file and installed dependencies."
    st.session_state.reply = reply
    st.rerun()
