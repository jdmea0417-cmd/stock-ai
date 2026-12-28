"""한국투자증권 모의투자 API. 모의투자 서버로만 접속하며 실전 주소와 실전 거래 코드는 넣지 않는다."""
import json
import time
from datetime import date, datetime, timedelta

import requests

from config import ENV_FILE, PAPER

HOST = "https://openapivts.koreainvestment.com:29443"  # 모의투자 전용 서버
TOKEN_FILE = PAPER / "token.json"
PAUSE = 0.3                       # 서버 응답만 1~3초 걸려 더 쉴 필요가 없다. 제한에 걸리면 늘려 가며 다시 한다
RATE_LIMIT = "EGW00201"           # 초당 호출 초과. 서버가 처리하지 않은 요청이다
KEYS = ("KIS_MOCK_APP_KEY", "KIS_MOCK_APP_SECRET", "KIS_MOCK_ACCOUNT")


class KisError(RuntimeError):
    """증권사가 거절했다. 주문이 들어가지 않은 것이 확실하다."""


class KisUnknown(RuntimeError):
    """응답을 받지 못했다. 주문이 들어갔는지 알 수 없다."""


def credentials() -> dict:
    found = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key.strip() in KEYS and value.strip():
                found[key.strip()] = value.strip()
    missing = [k for k in KEYS if k not in found]
    if missing:
        raise KisError(f".env 에 {', '.join(missing)} 가 없습니다.")
    account = found["KIS_MOCK_ACCOUNT"].replace("-", "")
    if len(account) == 8:
        account += "01"  # 주식 위탁계좌의 상품코드
    if not (account.isdigit() and len(account) == 10):
        raise KisError("KIS_MOCK_ACCOUNT 는 12345678 또는 12345678-01 형식이어야 합니다.")
    return {"key": found[KEYS[0]], "secret": found[KEYS[1]], "cano": account[:8], "prod": account[8:]}


def num(value) -> int:
    return int(float(value or 0))


class KisMock:
    def __init__(self):
        c = credentials()
        self.session = requests.Session()  # 조회 전용. 주문은 끊긴 연결을 다시 쓰지 않도록 매번 새로 연결한다
        self.account = {"CANO": c["cano"], "ACNT_PRDT_CD": c["prod"]}
        self.headers = {"content-type": "application/json; charset=utf-8", "appkey": c["key"],
                        "appsecret": c["secret"], "custtype": "P"}
        self.headers["authorization"] = f"Bearer {self._token(c)}"

    def _token(self, c: dict) -> str:
        """토큰은 하루 동안 쓴다. 자주 발급하면 막히므로 저장해 두고 다시 쓴다."""
        if TOKEN_FILE.exists():
            saved = json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
            if saved["key_tail"] == c["key"][-4:] and datetime.fromisoformat(saved["until"]) > datetime.now() + timedelta(hours=2):
                return saved["token"]
        r = requests.post(f"{HOST}/oauth2/tokenP", timeout=15, json={
            "grant_type": "client_credentials", "appkey": c["key"], "appsecret": c["secret"]})
        body = r.json() if "json" in r.headers.get("content-type", "") else {}
        if "access_token" not in body:
            raise KisError(f"로그인 실패: {body.get('error_description', r.status_code)}")
        TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
        until = datetime.strptime(body["access_token_token_expired"], "%Y-%m-%d %H:%M:%S")
        TOKEN_FILE.write_text(json.dumps(
            {"token": body["access_token"], "until": until.isoformat(), "key_tail": c["key"][-4:]}), encoding="utf-8")
        return body["access_token"]

    def _call(self, method: str, path: str, tr_id: str, data: dict, cont: str = "") -> tuple[dict, str]:
        if not (tr_id.startswith("V") or tr_id == "FHKST01010100"):  # V: 모의투자 거래 코드, FH: 시세 조회
            raise KisError(f"모의투자 거래 코드가 아닙니다: {tr_id}")
        kwargs = {"json": data} if method == "POST" else {"params": data}
        for attempt in range(5):
            time.sleep(PAUSE * (attempt + 1))
            try:
                send = self.session.request if method == "GET" else requests.request
                r = send(method, HOST + path, timeout=15, allow_redirects=False,
                                     headers={**self.headers, "tr_id": tr_id, "tr_cont": cont}, **kwargs)
                body = r.json()
            except (requests.RequestException, ValueError) as exc:
                if method == "GET" and attempt < 4:
                    continue
                raise KisUnknown(type(exc).__name__) from exc
            if body.get("rt_cd") == "0":
                return body, r.headers.get("tr_cont", "")
            if body.get("msg_cd") == RATE_LIMIT:
                continue
            if method == "POST" and "rt_cd" not in body:
                raise KisUnknown(f"HTTP {r.status_code}")
            raise KisError(f"{body.get('msg_cd', r.status_code)} {str(body.get('msg1', '')).strip()}")
        raise KisError("초당 호출 제한이 풀리지 않습니다")

    def _pages(self, path: str, tr_id: str, params: dict) -> list[dict]:
        pages, cont = [], ""
        params = {**params, "CTX_AREA_FK100": "", "CTX_AREA_NK100": ""}
        for _ in range(30):
            body, more = self._call("GET", path, tr_id, params, cont)
            pages.append(body)
            if more not in ("F", "M"):
                return pages
            cont = "N"
            params |= {"CTX_AREA_FK100": body["ctx_area_fk100"], "CTX_AREA_NK100": body["ctx_area_nk100"]}
        raise KisError("연속 조회가 끝나지 않습니다")

    def balance(self) -> dict:
        """총평가액, D+2 예수금(오늘 매매까지 반영), 보유 종목."""
        pages = self._pages("/uapi/domestic-stock/v1/trading/inquire-balance", "VTTC8434R", {
            **self.account, "AFHR_FLPR_YN": "N", "OFL_YN": "", "INQR_DVSN": "02", "UNPR_DVSN": "01",
            "FUND_STTL_ICLD_YN": "N", "FNCG_AMT_AUTO_RDPT_YN": "N", "PRCS_DVSN": "00"})
        held = {}
        for r in (r for p in pages for r in p["output1"]):
            if num(r["hldg_qty"]) > 0:
                held[r["pdno"]] = {"name": r["prdt_name"], "qty": num(r["hldg_qty"]),
                                   "sellable": num(r["ord_psbl_qty"]), "price": num(r["prpr"]),
                                   "avg": float(r.get("pchs_avg_pric") or 0)}
        total = pages[-1]["output2"][0]
        return {"total": num(total["tot_evlu_amt"]), "cash": num(total["prvs_rcdl_excc_amt"]), "held": held}

    def buyable_cash(self, ticker: str, price: int) -> int:
        body, _ = self._call("GET", "/uapi/domestic-stock/v1/trading/inquire-psbl-order", "VTTC8908R", {
            **self.account, "PDNO": ticker, "ORD_UNPR": str(price), "ORD_DVSN": "00",
            "CMA_EVLU_AMT_ICLD_YN": "N", "OVRS_ICLD_YN": "N"})
        return num(body["output"]["nrcvb_buy_amt"])

    def quote(self, ticker: str) -> dict:
        body, _ = self._call("GET", "/uapi/domestic-stock/v1/quotations/inquire-price", "FHKST01010100",
                             {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": ticker})
        o = body["output"]
        return {"price": num(o["stck_prpr"]), "open": num(o["stck_oprc"]), "base": num(o["stck_sdpr"])}

    def orders_today(self) -> list[dict]:
        return self.orders_on(date.today())

    def orders_on(self, when: date) -> list[dict]:
        day = when.strftime("%Y%m%d")
        pages = self._pages("/uapi/domestic-stock/v1/trading/inquire-daily-ccld", "VTTC0081R", {
            **self.account, "INQR_STRT_DT": day, "INQR_END_DT": day, "SLL_BUY_DVSN_CD": "00", "PDNO": "",
            "CCLD_DVSN": "00", "INQR_DVSN": "00", "INQR_DVSN_3": "00", "ORD_GNO_BRNO": "", "ODNO": "",
            "INQR_DVSN_1": "", "EXCG_ID_DVSN_CD": "KRX"})
        return [{"ticker": r["pdno"], "side": "sell" if r["sll_buy_dvsn_cd"] == "01" else "buy",
                 "qty": num(r["ord_qty"]), "filled": num(r["tot_ccld_qty"]), "price": float(r["avg_prvs"] or 0),
                 "rejected": num(r["rjct_qty"]), "name": r.get("prdt_name", ""), "time": r.get("ord_tmd", "")}
                for p in pages for r in p["output1"]]

    def order(self, side: str, ticker: str, qty: int, price: int = 0) -> str:
        """price 가 0 이면 시장가. 주문번호를 돌려준다."""
        if side not in ("buy", "sell") or qty <= 0:
            raise ValueError((side, qty))
        body, _ = self._call("POST", "/uapi/domestic-stock/v1/trading/order-cash",
                             "VTTC0012U" if side == "buy" else "VTTC0011U", {
                                 **self.account, "PDNO": ticker, "ORD_DVSN": "00" if price else "01",
                                 "ORD_QTY": str(qty), "ORD_UNPR": str(price), "EXCG_ID_DVSN_CD": "KRX",
                                 "SLL_TYPE": "01" if side == "sell" else "", "CNDT_PRIC": ""})
        return body["output"]["ODNO"]
