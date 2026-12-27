"""本地端寄送台股雙引擎量化週報（HTML 內文＋CSV／對帳圖附件）。

使用 Python 內建 smtplib（Gmail SSL 465），不需額外安裝套件。
請先在專案根目錄 .env 中設定：
  MAIL_USERNAME=your_gmail@gmail.com
  MAIL_PASSWORD=你的 16 碼 Gmail 應用程式密碼
  MAIL_TO=收件信箱（若寄給自己可填同一信箱）
"""

import argparse
import datetime
import mimetypes
import os
import smtplib
import ssl
import sys
from email.message import EmailMessage
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def load_dotenv_file(env_path: Path) -> None:
    """輕量載入專案根目錄 .env 檔案"""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def send_report(
    report_path: Path,
    attachments: list[Path],
    subject: str | None = None,
) -> None:
    """透過 Gmail SMTP (SSL 465) 寄出 HTML 週報與附件"""
    username = os.environ.get("MAIL_USERNAME", "").strip()
    password = os.environ.get("MAIL_PASSWORD", "").strip().replace(" ", "")
    mail_to = os.environ.get("MAIL_TO", "").strip() or username

    missing = [
        name
        for name, val in [
            ("MAIL_USERNAME", username),
            ("MAIL_PASSWORD", password),
            ("MAIL_TO", mail_to),
        ]
        if not val
    ]
    if missing:
        raise RuntimeError(
            f"缺少必要的寄信環境變數：{', '.join(missing)}。\n"
            "請在 .env 中取消註解並填入 MAIL_USERNAME、MAIL_PASSWORD（16 碼 Gmail 應用程式密碼）與 MAIL_TO。"
        )

    if not report_path.exists():
        raise FileNotFoundError(f"找不到週報檔案：{report_path}，請先執行 free_tw_all_picker.py。")

    now_tw = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    is_short = "short_term" in report_path.name.lower()
    default_subj = f"【{today_str}台股短期】" if is_short else f"【{today_str}台股周報長線v4.4 選股趨勢TOP4】"
    final_subject = subject or default_subj

    msg = EmailMessage()
    msg["Subject"] = final_subject
    msg["From"] = f"TW Stock Bot <{username}>"
    msg["To"] = mail_to
    msg.set_content("此為台股雙引擎量化週報，請以支援 HTML 之信箱檢視完整內容與附件。")
    msg.add_alternative(report_path.read_text(encoding="utf-8"), subtype="html")

    attached_names: list[str] = []
    for file_path in attachments:
        if not file_path.exists():
            continue
        mime_type, _ = mimetypes.guess_type(str(file_path))
        if mime_type and "/" in mime_type:
            maintype, subtype = mime_type.split("/", 1)
        else:
            maintype, subtype = "application", "octet-stream"
        msg.add_attachment(
            file_path.read_bytes(),
            maintype=maintype,
            subtype=subtype,
            filename=file_path.name,
        )
        attached_names.append(file_path.name)

    ctx = ssl.create_default_context()
    last_err = None
    sent = False

    def _auth_and_send(smtp: smtplib.SMTP) -> None:
        smtp.user = username
        smtp.password = password
        # 優先使用 AUTH LOGIN 取得最明確的 Gmail 驗證回應，避免部分環境下 AUTH PLAIN 直接斷線
        code, resp = smtp.auth("LOGIN", smtp.auth_login, initial_response_ok=False)
        if code not in (235, 503):
            raise smtplib.SMTPAuthenticationError(code, resp)
        smtp.send_message(msg)

    # 優先嘗試 SSL 465，若連線異常再自動改用 STARTTLS 587
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=25, context=ctx) as smtp:
            smtp.ehlo()
            _auth_and_send(smtp)
            sent = True
    except smtplib.SMTPAuthenticationError as auth_err:
        if auth_err.smtp_code == 534:
            raise RuntimeError(
                "Gmail 驗證失敗（534 Application-specific password required）：\n"
                "您目前在 MAIL_PASSWORD 填入的可能是「一般 Google 登入密碼」，而非「Gmail 應用程式密碼」。\n"
                "請前往 https://myaccount.google.com/apppasswords 建立一組 16 碼應用程式密碼，再貼回 .env 的 MAIL_PASSWORD。"
            ) from auth_err
        raise RuntimeError(
            f"Gmail 帳號或應用程式密碼驗證失敗（{auth_err.smtp_code}）：請確認 .env 中的 MAIL_USERNAME 與 16 碼 MAIL_PASSWORD 是否正確。"
        ) from auth_err
    except Exception as e:
        last_err = e
        print(f"Port 465 (SSL) 連線異常（{e}），改以 Port 587 (STARTTLS) 重試...")

    if not sent:
        try:
            with smtplib.SMTP("smtp.gmail.com", 587, timeout=25) as smtp:
                smtp.ehlo()
                smtp.starttls(context=ctx)
                smtp.ehlo()
                _auth_and_send(smtp)
                sent = True
        except smtplib.SMTPAuthenticationError as auth_err:
            if auth_err.smtp_code == 534:
                raise RuntimeError(
                    "Gmail 驗證失敗（534 Application-specific password required）：\n"
                    "請改用 16 碼「Gmail 應用程式密碼」（https://myaccount.google.com/apppasswords），不可使用一般登入密碼。"
                ) from auth_err
            raise RuntimeError(
                f"Gmail 帳號或應用程式密碼驗證失敗（{auth_err.smtp_code}）：請確認 .env 中的 MAIL_USERNAME 與 16 碼 MAIL_PASSWORD 是否正確。"
            ) from auth_err
        except Exception as e:
            raise RuntimeError(f"Port 465 ({last_err}) 與 Port 587 ({e}) 皆無法寄出") from e

    print(f"已成功寄出週報至：{mail_to}")
    print(f"信件主旨：{final_subject}")
    print(f"隨信附件：{', '.join(attached_names) if attached_names else '無'}")


def main() -> int:
    load_dotenv_file(BASE_DIR / ".env")

    parser = argparse.ArgumentParser(description="本地端寄送台股雙引擎量化週報")
    parser.add_argument("--report", default="report.html", help="HTML 週報路徑（預設：report.html）")
    parser.add_argument("--subject", default=None, help="自訂信件主旨")
    parser.add_argument(
        "--extra-attach",
        nargs="*",
        default=[],
        help="額外隨信附檔之檔名清單（例如 backtest_lab_chart.png backtest_comparison.csv）",
    )
    args = parser.parse_args()

    report_file = BASE_DIR / args.report
    if "short_term" in report_file.name.lower():
        base_attach = [BASE_DIR / "short_term_picks.csv"]
    else:
        base_attach = [BASE_DIR / "tw_all_free_picks.csv", BASE_DIR / "performance_chart.png"]
    attach_files = list(dict.fromkeys(base_attach + [BASE_DIR / name for name in args.extra_attach]))
    try:
        send_report(report_file, attach_files, subject=args.subject)
        return 0
    except Exception as e:
        print(f"寄信失敗：{e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
