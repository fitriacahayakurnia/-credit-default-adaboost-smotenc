# File ini belum dipakai (seluruh isinya masih di-comment seperti di app.py asli).
# Disimpan di sini supaya halaman Prediksi Nasabah tidak hilang.

# =====================================================
# HALAMAN PREDIKSI NASABAH
# =====================================================

# elif menu == "Prediksi Nasabah":

#     st.markdown("""
#     <div class="hero">
#         <h1>💜 Prediksi Risiko Nasabah</h1>
#         <p>
#         Masukkan informasi nasabah kartu kredit untuk
#         mengetahui hasil prediksi risiko gagal bayar
#         menggunakan model Manual AdaBoost.
#         </p>
#     </div>
#     """, unsafe_allow_html=True)

#     st.info(
#         "Isi seluruh informasi nasabah sesuai data yang tersedia. "
#         "Prediksi menggunakan 23 fitur yang sama dengan model training."
#     )

#     categorical_options = {
#         "SEX": {
#             1: "Laki-laki",
#             2: "Perempuan"
#         },
#         "EDUCATION": {
#             0: "Tidak diketahui",
#             1: "Graduate School",
#             2: "University",
#             3: "High School",
#             4: "Others",
#             5: "Unknown",
#             6: "Unknown"
#         },
#         "MARRIAGE": {
#             0: "Tidak diketahui",
#             1: "Menikah",
#             2: "Belum menikah",
#             3: "Lainnya"
#         }
#     }

#     payment_features = [
#         "PAY_0", "PAY_2", "PAY_3",
#         "PAY_4", "PAY_5", "PAY_6"
#     ]

#     bill_features = [
#         "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
#         "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"
#     ]

#     payment_amount_features = [
#         "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
#         "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
#     ]

#     feature_labels = {
#         "LIMIT_BAL": "Limit Kredit",
#         "SEX": "Jenis Kelamin",
#         "EDUCATION": "Pendidikan",
#         "MARRIAGE": "Status Pernikahan",
#         "AGE": "Usia"
#     }

#     with st.form("prediction_form"):

#         st.markdown("### 👤 Informasi Pribadi")

#         col1, col2, col3 = st.columns(3)

#         input_values = {}

#         for i, feature in enumerate(
#             ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
#         ):

#             with [col1, col2, col3][i % 3]:

#                 if feature == "SEX":
#                     selected = st.selectbox(
#                         "Jenis Kelamin",
#                         options=list(categorical_options["SEX"].keys()),
#                         format_func=lambda x: categorical_options["SEX"][x]
#                     )
#                     input_values[feature] = selected

#                 elif feature == "EDUCATION":
#                     selected = st.selectbox(
#                         "Pendidikan",
#                         options=list(categorical_options["EDUCATION"].keys()),
#                         format_func=lambda x: categorical_options["EDUCATION"][x]
#                     )
#                     input_values[feature] = selected

#                 elif feature == "MARRIAGE":
#                     selected = st.selectbox(
#                         "Status Pernikahan",
#                         options=list(categorical_options["MARRIAGE"].keys()),
#                         format_func=lambda x: categorical_options["MARRIAGE"][x]
#                     )
#                     input_values[feature] = selected

#                 elif feature == "LIMIT_BAL":
#                     input_values[feature] = st.number_input(
#                         "Limit Kredit (NT dollar)",
#                         min_value=0,
#                         value=50000,
#                         step=10000
#                     )

#                 elif feature == "AGE":
#                     input_values[feature] = st.number_input(
#                         "Usia (tahun)",
#                         min_value=18,
#                         max_value=100,
#                         value=25,
#                         step=1
#                     )

#         st.divider()

#         st.markdown("### 💳 Riwayat Status Pembayaran")
#         st.caption(
#             "Nilai status pembayaran mengikuti kode pada dataset UCI."
#         )

#         pay_labels = {
#             -2: "-2 (Tidak ada konsumsi)",
#             -1: "-1 (Dibayar penuh)",
#             0: "0 (Revolving credit)",
#             1: "1 (Terlambat 1 bulan)",
#             2: "2 (Terlambat 2 bulan)",
#             3: "3 (Terlambat 3 bulan)",
#             4: "4 (Terlambat 4 bulan)",
#             5: "5 (Terlambat 5 bulan)",
#             6: "6 (Terlambat 6 bulan)",
#             7: "7 (Terlambat 7 bulan)",
#             8: "8 (Terlambat 8 bulan atau lebih)"
#         }

#         pay_cols = st.columns(3)

#         for i, feature in enumerate(payment_features):
#             with pay_cols[i % 3]:
#                 input_values[feature] = st.selectbox(
#                     feature,
#                     options=list(pay_labels.keys()),
#                     format_func=lambda x: pay_labels[x],
#                     index=2
#                 )

#         st.divider()

#         st.markdown("### 🧾 Jumlah Tagihan Bulanan")
#         st.caption("Masukkan jumlah tagihan dalam NT dollar.")

#         bill_cols = st.columns(3)

#         for i, feature in enumerate(bill_features):
#             with bill_cols[i % 3]:
#                 input_values[feature] = st.number_input(
#                     feature,
#                     min_value=-1000000,
#                     max_value=10000000,
#                     value=5000,
#                     step=1000
#                 )

#         st.divider()

#         st.markdown("### 💰 Jumlah Pembayaran Bulanan")
#         st.caption("Masukkan jumlah pembayaran dalam NT dollar.")

#         amount_cols = st.columns(3)

#         for i, feature in enumerate(payment_amount_features):
#             with amount_cols[i % 3]:
#                 input_values[feature] = st.number_input(
#                     feature,
#                     min_value=0,
#                     max_value=10000000,
#                     value=1000,
#                     step=1000
#                 )

#         st.divider()

#         submitted = st.form_submit_button(
#             "✨ Prediksi Risiko Nasabah",
#             use_container_width=True
#         )

#     if submitted:

#         # Susun fitur mengikuti urutan training
#         input_df = pd.DataFrame(
#             [[input_values[feature] for feature in feature_names]],
#             columns=feature_names
#         )

#         prediction = int(model.predict(input_df)[0])

#         st.divider()
#         st.subheader("🌸 Hasil Prediksi")

#         if prediction == 1:

#             st.markdown("""
#             <div class="result-card">
#                 <h2 style="color:#A64D70 !important;">
#                     ⚠️ Berisiko Default
#                 </h2>
#                 <p>
#                     Model memprediksi nasabah termasuk
#                     dalam kategori gagal bayar.
#                 </p>
#             </div>
#             """, unsafe_allow_html=True)

#             st.warning(
#                 "Nasabah diprediksi memiliki risiko gagal bayar "
#                 "berdasarkan pola yang dipelajari model."
#             )

#         else:

#             st.markdown("""
#             <div class="result-card">
#                 <h2 style="color:#5E8B75 !important;">
#                     💚 Tidak Default
#                 </h2>
#                 <p>
#                     Model memprediksi nasabah termasuk
#                     dalam kategori tidak gagal bayar.
#                 </p>
#             </div>
#             """, unsafe_allow_html=True)

#             st.success(
#                 "Nasabah diprediksi termasuk kategori tidak default "
#                 "berdasarkan pola yang dipelajari model."
#             )

#         st.caption(
#             "Hasil merupakan prediksi model penelitian, "
#             "bukan keputusan kredit atau jaminan kondisi keuangan nasabah."
#         )

#         with st.expander("Lihat data yang dimasukkan"):
#             st.dataframe(
#                 input_df,
#                 use_container_width=True,
#                 hide_index=True
#             )
